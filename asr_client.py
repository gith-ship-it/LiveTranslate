import logging
import multiprocessing as mp
import threading
import time
import uuid
from multiprocessing.connection import Connection

from asr_worker import worker_main

log = logging.getLogger("LiveTranslate.ASRClient")


class ASRClientError(RuntimeError):
    pass


class ASRWorkerError(ASRClientError):
    def __init__(self, error: dict):
        self.error = error
        self.recoverable = bool(error.get("recoverable", True))
        super().__init__(error.get("message", "ASR worker error"))


class ASRWorkerTimeout(ASRClientError):
    pass


class ASRWorkerExited(ASRClientError):
    pass


class ASRClient:
    """Main-process proxy for a single ASR worker process."""

    def __init__(
        self,
        config: dict,
        ready_timeout: float = 180.0,
        request_timeout: float = 120.0,
        shutdown_timeout: float = 5.0,
    ):
        self.config = dict(config)
        self.ready_timeout = ready_timeout
        self.request_timeout = request_timeout
        self.shutdown_timeout = shutdown_timeout
        self._ctx = mp.get_context("spawn")
        self._conn: Connection | None = None
        self._process: mp.Process | None = None
        # _lock serializes pipe requests (wait_ready / _request).
        # _lifecycle_lock serializes start / shutdown / terminate without blocking
        # behind a hung inference call holding _lock.
        # _state_lock protects short-held handle/status reads and updates.
        self._lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._status = "created"

    @property
    def status(self) -> str:
        with self._state_lock:
            if self._process is not None and self._process.exitcode is not None:
                if self._status not in ("failed", "stopping", "stopped"):
                    self._status = "exited"
            return self._status

    @property
    def pid(self) -> int | None:
        with self._state_lock:
            proc = self._process
        return proc.pid if proc is not None else None

    @property
    def worker_pid(self) -> int | None:
        with self._state_lock:
            proc = self._process
        if proc is None:
            return None
        try:
            return proc.pid if proc.is_alive() else None
        except Exception:
            return None

    def start(self):
        with self._lifecycle_lock:
            with self._state_lock:
                if self._process is not None:
                    return
            parent_conn, child_conn = self._ctx.Pipe(duplex=True)
            name = f"ASRWorker-{self.config.get('engine_type', 'unknown')}"
            process = self._ctx.Process(
                target=worker_main,
                args=(child_conn, self.config),
                name=name,
            )
            process.daemon = True
            process.start()
            child_conn.close()
            self._stop_event.clear()
            with self._state_lock:
                self._conn = parent_conn
                self._process = process
                self._status = "starting"
            log.info(f"ASR worker started: pid={process.pid}, name={name}")

    def wait_ready(self, timeout: float | None = None):
        timeout = self.ready_timeout if timeout is None else timeout
        with self._lock:
            self._ensure_started()
            with self._state_lock:
                self._status = "loading"
            response = self._recv_response(timeout, expected_id=None)
            if not response.get("ok"):
                with self._state_lock:
                    self._status = "failed"
                raise ASRWorkerError(response.get("error") or {})
            if response.get("type") != "ready":
                with self._state_lock:
                    self._status = "failed"
                raise ASRClientError(
                    f"Unexpected ASR worker startup response: {response.get('type')}"
                )
            with self._state_lock:
                self._status = "ready"
            log.info(
                f"ASR worker ready: pid={self.pid}, "
                f"{response.get('payload') or {}}"
            )
            return response.get("payload")

    def transcribe(self, audio, word_timestamps: bool = False, **kwargs):
        payload = {"audio": audio, "word_timestamps": word_timestamps}
        payload.update(kwargs)
        response = self._request("transcribe", payload, timeout=self.request_timeout)
        return response.get("payload")

    def set_language(self, language: str):
        self._request(
            "set_language",
            {"language": language},
            timeout=min(10.0, self.request_timeout),
        )

    def set_input_padding(self, pad_seconds):
        self._request(
            "set_input_padding",
            {"pad_seconds": pad_seconds},
            timeout=min(10.0, self.request_timeout),
        )

    def shutdown(self, timeout: float | None = None):
        wait_timeout = self.shutdown_timeout if timeout is None else timeout
        with self._lifecycle_lock:
            self._stop_event.set()
            with self._state_lock:
                process = self._process
                conn = self._conn
                if process is None and conn is None:
                    if self._status not in ("stopped", "failed"):
                        self._status = "stopped"
                    return
                self._status = "stopping"

            got_io_lock = self._lock.acquire(blocking=False)
            try:
                if got_io_lock:
                    if process is not None and process.is_alive() and conn is not None:
                        msg_id = uuid.uuid4().hex
                        try:
                            conn.send(
                                {"id": msg_id, "type": "shutdown", "payload": {}}
                            )
                            if conn.poll(wait_timeout):
                                try:
                                    conn.recv()
                                except (EOFError, BrokenPipeError, OSError, ValueError):
                                    pass
                        except (BrokenPipeError, EOFError, OSError, ValueError):
                            pass
                    if process is not None:
                        process.join(timeout=wait_timeout)
                        if process.is_alive():
                            log.warning(
                                f"ASR worker did not exit, terminating pid={process.pid}"
                            )
                            process.terminate()
                            process.join(timeout=wait_timeout)
                        if process.is_alive():
                            log.warning(
                                f"ASR worker did not terminate, killing pid={process.pid}"
                            )
                            process.kill()
                            process.join(timeout=min(1.0, wait_timeout))
                else:
                    # Worker is currently busy/hung inside an inference or load call
                    # holding self._lock. Terminate the subprocess immediately so
                    # shutdown never deadlocks behind a stuck request.
                    if process is not None and process.is_alive():
                        log.warning(
                            f"ASR worker busy during shutdown, terminating pid={process.pid}"
                        )
                        process.terminate()
                        process.join(timeout=wait_timeout)
                        if process.is_alive():
                            log.warning(
                                f"ASR worker did not terminate, killing pid={process.pid}"
                            )
                            process.kill()
                            process.join(timeout=min(1.0, wait_timeout))
            finally:
                if got_io_lock:
                    self._lock.release()

            self._close_handles(expected_process=process, expected_conn=conn)
            with self._state_lock:
                self._status = "stopped"
            log.info("ASR worker stopped")

    def terminate(self, timeout: float | None = None):
        wait_timeout = self.shutdown_timeout if timeout is None else timeout
        with self._lifecycle_lock:
            self._stop_event.set()
            with self._state_lock:
                process = self._process
                conn = self._conn
                if process is None and conn is None:
                    return
                if self._status not in ("stopping", "stopped"):
                    self._status = "failed"

            if process is not None and process.is_alive():
                try:
                    process.terminate()
                except Exception:
                    pass
                process.join(timeout=wait_timeout)
                if process.is_alive():
                    try:
                        process.kill()
                    except Exception:
                        pass
                    process.join(timeout=min(1.0, wait_timeout))

            self._close_handles(expected_process=process, expected_conn=conn)

    def _request(self, request_type: str, payload: dict, timeout: float):
        with self._lock:
            self._ensure_ready()
            msg_id = uuid.uuid4().hex
            with self._state_lock:
                conn = self._conn
            if conn is None:
                self._mark_exited()
                raise ASRWorkerExited("ASR worker pipe closed")
            try:
                conn.send(
                    {"id": msg_id, "type": request_type, "payload": payload}
                )
            except (BrokenPipeError, EOFError, OSError, ValueError) as exc:
                self._mark_exited()
                raise ASRWorkerExited(f"ASR worker pipe closed: {exc}") from exc

            with self._state_lock:
                previous_status = self._status
                if request_type == "transcribe":
                    self._status = "busy"
            try:
                response = self._recv_response(timeout, expected_id=msg_id)
            finally:
                with self._state_lock:
                    if self._status == "busy":
                        self._status = previous_status

            if not response.get("ok"):
                raise ASRWorkerError(response.get("error") or {})
            return response

    def _mark_exited(self):
        with self._state_lock:
            if self._status not in ("stopping", "stopped"):
                self._status = "exited"

    def _recv_response(self, timeout: float, expected_id: str | None):
        deadline = time.monotonic() + timeout
        while True:
            if self._stop_event.is_set():
                self._mark_exited()
                raise ASRWorkerExited("ASR worker shutdown requested")

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                with self._state_lock:
                    if self._status not in ("stopping", "stopped"):
                        self._status = "failed"
                self.terminate()
                raise ASRWorkerTimeout(
                    f"ASR worker response timed out after {timeout:g}s"
                )

            with self._state_lock:
                conn = self._conn
                process = self._process

            if conn is None:
                self._mark_exited()
                raise ASRWorkerExited("ASR worker pipe closed")

            try:
                has_data = conn.poll(min(0.2, remaining))
            except (EOFError, BrokenPipeError, OSError, ValueError) as exc:
                self._mark_exited()
                raise ASRWorkerExited(f"ASR worker pipe closed: {exc}") from exc

            if has_data:
                try:
                    response = conn.recv()
                except (EOFError, BrokenPipeError, OSError, ValueError) as exc:
                    self._mark_exited()
                    raise ASRWorkerExited(f"ASR worker pipe closed: {exc}") from exc
                if expected_id is None or response.get("id") == expected_id:
                    return response
                raise ASRClientError(
                    "ASR worker response id mismatch: "
                    f"expected={expected_id}, got={response.get('id')}"
                )

            if process is not None and process.exitcode is not None:
                self._mark_exited()
                raise ASRWorkerExited(
                    f"ASR worker exited with code {process.exitcode}"
                )

    def _ensure_started(self):
        with self._state_lock:
            started = self._process is not None and self._conn is not None
        if not started:
            raise ASRClientError("ASR worker has not been started")

    def _ensure_ready(self):
        current_status = self.status
        if current_status == "exited":
            raise ASRWorkerExited("ASR worker has exited")
        self._ensure_started()
        if current_status != "ready":
            raise ASRClientError(f"ASR worker is not ready: {current_status}")

    def _close_handles(self, expected_process=None, expected_conn=None):
        with self._state_lock:
            conn = (
                self._conn
                if expected_conn is None or self._conn is expected_conn
                else None
            )
            if expected_conn is None or self._conn is expected_conn:
                self._conn = None
            if expected_process is None or self._process is expected_process:
                self._process = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
