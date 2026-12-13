import ast
import importlib.util
import os
import sys
import threading
import time
import types
from pathlib import Path, PosixPath

import httpx
import numpy as np
import pytest

import asr_remote
import asr_worker
import model_manager
from asr_client import (
    ASRClient,
    ASRWorkerError,
    ASRWorkerExited,
    ASRWorkerTimeout,
)

ROOT = Path(__file__).resolve().parent.parent


# ── ASRClient IPC & shutdown decoupling (BUG-07, BUG-47) ──


class _FakeProcess:
    def __init__(self, pid=12345, exitcode=None):
        self.pid = pid
        self.exitcode = exitcode
        self.terminated = False
        self.killed = False

    def is_alive(self):
        return self.exitcode is None

    def terminate(self):
        self.terminated = True
        self.exitcode = -15

    def kill(self):
        self.killed = True
        self.exitcode = -9

    def join(self, timeout=None):
        pass


class _FakeConn:
    def __init__(self, poll_exc=None, recv_exc=None, has_data=True, response=None):
        self.poll_exc = poll_exc
        self.recv_exc = recv_exc
        self.has_data = has_data
        self.response = response
        self.closed = False
        self.sent = []

    def send(self, msg):
        self.sent.append(msg)

    def poll(self, timeout=0):
        if self.poll_exc is not None:
            raise self.poll_exc
        return self.has_data

    def recv(self):
        if self.recv_exc is not None:
            raise self.recv_exc
        return self.response

    def close(self):
        self.closed = True


@pytest.mark.parametrize(
    "exc",
    [BrokenPipeError("broken"), EOFError("eof"), OSError("os"), ValueError("closed")],
)
def test_asr_client_recv_handles_poll_and_recv_errors(exc):
    for fail_stage in ("poll", "recv"):
        client = ASRClient({"engine_type": "whisper"}, request_timeout=5.0)
        client._process = _FakeProcess()
        client._status = "ready"
        if fail_stage == "poll":
            client._conn = _FakeConn(poll_exc=exc)
        else:
            client._conn = _FakeConn(has_data=True, recv_exc=exc)

        with pytest.raises(ASRWorkerExited):
            client._recv_response(timeout=1.0, expected_id="abc")
        assert client.status == "exited"


def test_asr_client_ensure_ready_raises_exited_when_worker_died():
    client = ASRClient({"engine_type": "whisper"})
    client._process = _FakeProcess(pid=777, exitcode=1)
    client._conn = _FakeConn()
    client._status = "ready"

    assert client.status == "exited"
    assert client.worker_pid is None
    with pytest.raises(ASRWorkerExited):
        client._ensure_ready()


def test_asr_client_shutdown_and_terminate_do_not_deadlock_behind_lock():
    for method_name in ("shutdown", "terminate"):
        client = ASRClient({"engine_type": "whisper"}, shutdown_timeout=0.5)
        proc = _FakeProcess(pid=4242, exitcode=None)
        conn = _FakeConn()
        client._process = proc
        client._conn = conn
        client._status = "busy"
        assert client.worker_pid == 4242

        lock_acquired = threading.Event()
        release_lock = threading.Event()

        def _hold_inference_lock():
            with client._lock:
                lock_acquired.set()
                release_lock.wait(timeout=2.0)

        holder = threading.Thread(target=_hold_inference_lock, daemon=True)
        holder.start()
        assert lock_acquired.wait(timeout=1.0)

        t0 = time.monotonic()
        getattr(client, method_name)(timeout=0.2)
        elapsed = time.monotonic() - t0

        release_lock.set()
        holder.join(timeout=1.0)

        assert elapsed < 0.5
        assert proc.terminated is True
        assert conn.closed is True
        assert client.worker_pid is None


# ── RemoteASREngine error propagation & lifecycle (BUG-33) ──


def test_remote_asr_closes_client_on_health_failure(monkeypatch):
    closed = []

    class _FailClient:
        def __init__(self, **kwargs):
            pass

        def get(self, url):
            raise httpx.ConnectError("unreachable")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(asr_remote.httpx, "Client", _FailClient)
    with pytest.raises(ConnectionError):
        asr_remote.RemoteASREngine("http://127.0.0.1:8765")
    assert closed == [True]


def test_remote_asr_propagates_errors_and_tracks_status(monkeypatch):
    post_behavior = {"action": None}
    closed = []

    class _FakeResp:
        def __init__(self, payload, status_code=200):
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self):
            if self.status_code >= 400:
                req = httpx.Request("POST", "http://127.0.0.1:8765/transcribe")
                resp = httpx.Response(self.status_code, request=req)
                raise httpx.HTTPStatusError("err", request=req, response=resp)

        def json(self):
            return self._payload

    class _MockClient:
        def __init__(self, **kwargs):
            pass

        def get(self, url):
            return _FakeResp({"status": "ok", "model": "medium"})

        def post(self, url, content=None):
            return post_behavior["action"]()

        def close(self):
            closed.append(True)

    monkeypatch.setattr(asr_remote.httpx, "Client", _MockClient)
    engine = asr_remote.RemoteASREngine("http://127.0.0.1:8765")
    assert engine.status == "ready"
    assert engine.worker_pid is None
    assert engine.pid is None

    audio = np.zeros(1600, dtype=np.float32)

    post_behavior["action"] = lambda: (_ for _ in ()).throw(
        httpx.ReadTimeout("timed out")
    )
    with pytest.raises(ASRWorkerTimeout):
        engine.transcribe(audio)

    post_behavior["action"] = lambda: _FakeResp({}, status_code=503)
    with pytest.raises(ASRWorkerError):
        engine.transcribe(audio)

    post_behavior["action"] = lambda: (_ for _ in ()).throw(
        httpx.ConnectError("dropped")
    )
    with pytest.raises(ASRWorkerError):
        engine.transcribe(audio)

    post_behavior["action"] = lambda: _FakeResp(
        {"text": "hello", "language": "en", "elapsed": 0.1}
    )
    res = engine.transcribe(audio)
    assert res == {"text": "hello", "language": "en", "language_name": "en"}

    engine.shutdown()
    assert engine.status == "stopped"
    assert closed == [True]
    with pytest.raises(ASRWorkerExited):
        engine.transcribe(audio)


# ── model_manager completeness, fallback & ModelScope >=1.38 repo root (BUG-31, BUG-32, BUG-48) ──


def _write_sized(path: Path, size: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x01" * size)


def test_model_manager_rejects_incomplete_and_hidden_ms_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(model_manager, "_QWEN_MIN_BYTES", 100)

    # 1. Incomplete files / hidden ._____temp staging dir must be rejected
    ms_dir = tmp_path / "modelscope" / "iic" / "SenseVoiceSmall"
    (ms_dir / "config.yaml").parent.mkdir(parents=True, exist_ok=True)
    (ms_dir / "config.yaml").write_text("model: SenseVoiceSmall\n", encoding="utf-8")
    _write_sized(ms_dir / "model.pt.incomplete", 200)
    _write_sized(ms_dir / "._____temp" / "model.pt", 500)
    assert model_manager._ms_repo_complete("iic", "SenseVoiceSmall", min_bytes=100) is False

    # 2. Real weights pass
    _write_sized(ms_dir / "model.pt", 200)
    assert model_manager._ms_repo_complete("iic", "SenseVoiceSmall", min_bytes=100) is True

    # 3. Nano model without Qwen3-0.6B weights fails require_qwen=True
    nano_dir = tmp_path / "modelscope" / "FunAudioLLM" / "Fun-ASR-Nano-2512"
    nano_dir.mkdir(parents=True, exist_ok=True)
    (nano_dir / "config.yaml").write_text(
        "llm_conf:\n  init_param_path: Qwen3-0.6B\n", encoding="utf-8"
    )
    _write_sized(nano_dir / "model.pt", 200)
    assert model_manager.qwen_weights_present(nano_dir, min_bytes=100) is False
    assert (
        model_manager._ms_repo_complete(
            "FunAudioLLM", "Fun-ASR-Nano-2512", min_bytes=100, require_qwen=True
        )
        is False
    )

    # Broken symlink inside Qwen3-0.6B still rejected
    qwen_dir = nano_dir / "Qwen3-0.6B"
    qwen_dir.mkdir()
    (qwen_dir / "model.safetensors").symlink_to(qwen_dir / "missing.blob")
    assert model_manager.qwen_weights_present(nano_dir, min_bytes=100) is False

    # Real Qwen weights pass
    (qwen_dir / "model.safetensors").unlink()
    _write_sized(qwen_dir / "model.safetensors", 150)
    assert model_manager.qwen_weights_present(nano_dir, min_bytes=100) is True
    assert (
        model_manager._ms_repo_complete(
            "FunAudioLLM", "Fun-ASR-Nano-2512", min_bytes=100, require_qwen=True
        )
        is True
    )


def test_model_manager_hf_validation_and_newest_snapshot_fallback(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)

    hf_repo = tmp_path / "huggingface" / "hub" / "models--FunAudioLLM--SenseVoiceSmall"
    blobs = hf_repo / "blobs"
    blobs.mkdir(parents=True)

    # Broken snapshot (newest mtime) with symlink pointing to .incomplete blob
    bad_snap = hf_repo / "snapshots" / "rev_bad"
    bad_snap.mkdir(parents=True)
    _write_sized(bad_snap / "config.yaml", 20)
    inc_blob = blobs / "abc.incomplete"
    _write_sized(inc_blob, 500)
    (bad_snap / "model.pt").symlink_to(inc_blob)

    assert (
        model_manager._hf_repo_complete("FunAudioLLM", "SenseVoiceSmall", min_bytes=100)
        is False
    )

    # Valid snapshot (older mtime) + second valid snapshot (even newer mtime)
    good_old = hf_repo / "snapshots" / "rev_old"
    good_old.mkdir(parents=True)
    _write_sized(good_old / "config.yaml", 20)
    real_blob = blobs / "real_weights"
    _write_sized(real_blob, 200)
    (good_old / "model.pt").symlink_to(real_blob)

    good_new = hf_repo / "snapshots" / "rev_new"
    good_new.mkdir(parents=True)
    _write_sized(good_new / "config.yaml", 20)
    (good_new / "model.pt").symlink_to(real_blob)

    os.utime(good_old, (1_000, 1_000))
    os.utime(good_new, (2_000, 2_000))
    os.utime(bad_snap, (3_000, 3_000))

    snap = model_manager._hf_valid_snapshot(
        "FunAudioLLM", "SenseVoiceSmall", min_bytes=100
    )
    assert snap == good_new

    # get_local_model_path falls back from preferred hub="ms" to valid HF cache
    orig_dir_complete = model_manager._dir_complete
    monkeypatch.setattr(
        model_manager,
        "_dir_complete",
        lambda d, min_bytes=50_000_000, **kw: orig_dir_complete(
            d, min_bytes=100, **kw
        ),
    )
    found = model_manager.get_local_model_path("sensevoice", hub="ms")
    assert found == str(good_new)


def test_model_manager_ms138_cache_entry_repo_root_and_dir_size_dedup(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)

    repo_root = tmp_path / "modelscope" / "models" / "iic--SenseVoiceSmall"
    blob_file = repo_root / "blobs" / "sha256_deadbeef"
    snap_dir = repo_root / "snapshots" / "rev1"
    snap_dir.mkdir(parents=True)
    _write_sized(blob_file, 4096)
    (snap_dir / "model.pt").symlink_to(blob_file)

    entries = model_manager.get_cache_entries()
    ms_entries = [p for label, p in entries if label == "SenseVoice Small (ModelScope)"]
    assert ms_entries == [repo_root]

    # dir_size must not double-count the symlinked blob
    assert model_manager.dir_size(repo_root) == 4096


# ── asr_worker CPU compute_type mapping & Windows CUDA DLL registration (BUG-03, BUG-50) ──


def test_asr_worker_cpu_compute_type_and_device_normalization(monkeypatch):
    assert asr_worker._parse_device("cuda:1 (NVIDIA RTX 5060 Ti)") == ("cuda", 1)
    assert asr_worker._parse_device("cpu") == ("cpu", 0)

    captured_whisper = []
    captured_funasr = []

    fake_asr_engine = types.ModuleType("asr_engine")

    class _FakeASREngine:
        def __init__(self, **kwargs):
            captured_whisper.append(kwargs)

        def set_language(self, lang):
            pass

    fake_asr_engine.ASREngine = _FakeASREngine
    monkeypatch.setitem(sys.modules, "asr_engine", fake_asr_engine)

    fake_asr_funasr = types.ModuleType("asr_funasr")

    class _FakeFunASREngine:
        def __init__(self, **kwargs):
            captured_funasr.append(kwargs)

        def set_language(self, lang):
            pass

    fake_asr_funasr.FunASREngine = _FakeFunASREngine
    monkeypatch.setitem(sys.modules, "asr_funasr", fake_asr_funasr)

    for bad_ct in ("float16", "int8_float16", "bfloat16", "int8_bfloat16"):
        asr_worker._load_engine(
            {
                "engine_type": "whisper",
                "model_size": "small",
                "device": "cpu",
                "compute_type": bad_ct,
                "language": "auto",
            }
        )
    assert [c["compute_type"] for c in captured_whisper] == ["int8"] * 4
    assert all(c["device"] == "cpu" for c in captured_whisper)

    # FunASR receives normalized worker_device without display suffix
    asr_worker._load_engine(
        {
            "engine_type": "funasr",
            "funasr_model": "sensevoice-small",
            "device": "cuda:1 (NVIDIA GeForce RTX 5060 Ti)",
            "hub": "hf",
            "language": "ja",
        }
    )
    assert captured_funasr[-1]["device"] == "cuda:1"


def test_asr_worker_windows_dll_registration(tmp_path, monkeypatch):
    # No-op on non-Windows
    monkeypatch.setattr(asr_worker.os, "name", "posix")
    assert asr_worker._register_windows_cuda_dll_dirs() == []

    # Simulate Windows site-packages with torch/lib and nvidia/*/bin
    sp = tmp_path / "site-packages"
    torch_lib = sp / "torch" / "lib"
    cublas_bin = sp / "nvidia" / "cublas" / "bin"
    cudnn_bin = sp / "nvidia" / "cudnn" / "bin"
    for d in (torch_lib, cublas_bin, cudnn_bin):
        d.mkdir(parents=True)

    handles = []

    def _fake_add_dll_dir(path):
        token = ("handle", path)
        handles.append(token)
        return token

    monkeypatch.setattr(asr_worker.os, "name", "nt")
    monkeypatch.setattr(asr_worker, "Path", PosixPath)
    monkeypatch.setattr(asr_worker.os, "add_dll_directory", _fake_add_dll_dir, raising=False)
    monkeypatch.setattr(asr_worker.site, "getsitepackages", lambda: [str(sp)])
    monkeypatch.setattr(asr_worker.site, "getusersitepackages", lambda: "")
    monkeypatch.setattr(asr_worker.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(asr_worker, "_WINDOWS_DLL_HANDLES", [])
    monkeypatch.setattr(asr_worker, "_WINDOWS_DLL_DIRS_REGISTERED", set())
    monkeypatch.setenv("PATH", "/usr/bin")

    added = asr_worker._register_windows_cuda_dll_dirs()
    assert str(torch_lib.resolve()) in added
    assert str(cublas_bin.resolve()) in added
    assert str(cudnn_bin.resolve()) in added
    assert len(asr_worker._WINDOWS_DLL_HANDLES) == len(added)
    for d in added:
        assert d in os.environ["PATH"].split(os.pathsep)


# ── asr_server cuda:N parsing & vad_filter default (BUG-49) ──


def test_asr_server_parse_device_and_vad_default(monkeypatch):
    fake_fastapi = types.ModuleType("fastapi")

    class _FakeApp:
        def __init__(self, **kwargs):
            self.state = types.SimpleNamespace()

        def on_event(self, _ev):
            return lambda fn: fn

        def post(self, _p):
            return lambda fn: fn

        def get(self, _p):
            return lambda fn: fn

    fake_fastapi.FastAPI = _FakeApp
    fake_fastapi.Request = object
    fake_conc = types.ModuleType("fastapi.concurrency")
    fake_conc.run_in_threadpool = lambda fn, *a, **kw: fn(*a, **kw)
    fake_resp = types.ModuleType("fastapi.responses")
    fake_resp.JSONResponse = dict
    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = object
    fake_uv = types.ModuleType("uvicorn")

    monkeypatch.setitem(sys.modules, "fastapi", fake_fastapi)
    monkeypatch.setitem(sys.modules, "fastapi.concurrency", fake_conc)
    monkeypatch.setitem(sys.modules, "fastapi.responses", fake_resp)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uv)

    spec = importlib.util.spec_from_file_location("_test_asr_server", ROOT / "asr_server.py")
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)

    assert srv._parse_device("cuda:2") == ("cuda", 2)
    assert srv._parse_device("cuda:2", device_index=0) == ("cuda", 0)
    assert srv._parse_device("cpu") == ("cpu", 0)

    seen_kwargs = {}

    class _FakeModel:
        def transcribe(self, audio, **kwargs):
            seen_kwargs.update(kwargs)
            seg = types.SimpleNamespace(text="hello")
            info = types.SimpleNamespace(language="en")
            return [seg], info

    srv._model = _FakeModel()
    text, lang = srv._run_transcription(np.zeros(1600, dtype=np.float32), None)
    assert (text, lang) == ("hello", "en")
    assert seen_kwargs["vad_filter"] is False


# ── funasr_nano/model.py attention_mask & llm_dtype preservation (BUG-04, BUG-08) ──


def test_funasr_nano_model_attention_mask_and_llm_dtype_preserved():
    src = (ROOT / "funasr_nano" / "model.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    # Verify structural invariants in FunASRNano.inference_llm
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FunASRNano"
    )
    inf_llm = next(
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == "inference_llm"
    )
    method_src = ast.get_source_segment(src, inf_llm)
    assert "attention_mask[:, : inputs_embeds.shape[1]]" in method_src
    assert "dtype=torch.long" in method_src
    assert "self.llm_dtype" in method_src
    assert "if first_param is None or first_param.dtype != target_dtype:" in method_src
    assert 'kwargs.get("llm_dtype", "fp32")' not in method_src


def test_funasr_nano_inference_llm_runtime_behavior_with_mock_torch(monkeypatch):
    """Execute FunASRNano.inference_llm directly with fake torch tensors to verify BUG-04 & BUG-08."""

    class _FakeTensor:
        def __init__(self, shape, dtype="float32", device="cuda"):
            self.shape = tuple(shape)
            self.ndim = len(self.shape)
            self.dtype = dtype
            self.device = device

        def __getitem__(self, key):
            if isinstance(key, tuple) and len(key) == 2 and isinstance(key[1], slice):
                stop = key[1].stop if key[1].stop is not None else self.shape[1]
                return _FakeTensor((self.shape[0], stop), dtype=self.dtype, device=self.device)
            return self

        def clamp(self, min=0):
            return self

        def to(self, dtype=None, device=None):
            return _FakeTensor(
                self.shape,
                dtype=dtype or self.dtype,
                device=device or self.device,
            )

    class _FakeCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.bfloat16 = "bf16"
    fake_torch.float16 = "fp16"
    fake_torch.float32 = "fp32"
    fake_torch.long = "int64"
    fake_torch.device = lambda d: types.SimpleNamespace(type=str(d).split(":")[0])
    fake_torch.autocast = lambda **kw: _FakeCtx()
    fake_torch.ones = lambda shape, dtype=None, device=None: _FakeTensor(
        shape, dtype=dtype, device=device
    )
    fake_nn = types.ModuleType("torch.nn")
    fake_nn.Module = object
    fake_torch.nn = fake_nn

    # Stub funasr / transformers / local ctc & tools imports used at module top level
    fake_funasr = types.ModuleType("funasr")
    fake_metrics = types.ModuleType("funasr.metrics")
    fake_acc = types.ModuleType("funasr.metrics.compute_acc")
    fake_acc.compute_accuracy = lambda *a, **kw: 0.0
    fake_reg = types.ModuleType("funasr.register")
    fake_reg.tables = types.SimpleNamespace(register=lambda *a, **kw: (lambda cls: cls))
    fake_tu = types.ModuleType("funasr.train_utils")
    fake_df = types.ModuleType("funasr.train_utils.device_funcs")
    fake_df.force_gatherable = lambda x, d: x
    fake_df.to_device = lambda x, d: x
    fake_utils = types.ModuleType("funasr.utils")
    fake_dw = types.ModuleType("funasr.utils.datadir_writer")
    fake_dw.DatadirWriter = object
    fake_lu = types.ModuleType("funasr.utils.load_utils")
    fake_lu.extract_fbank = lambda *a, **kw: None
    fake_lu.load_audio_text_image_video = lambda *a, **kw: None
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = object
    fake_ctc = types.ModuleType("ctc")
    fake_ctc.CTC = object
    fake_tools = types.ModuleType("tools")
    fake_tools_u = types.ModuleType("tools.utils")
    fake_tools_u.forced_align = lambda *a, **kw: []

    for k, v in {
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "funasr": fake_funasr,
        "funasr.metrics": fake_metrics,
        "funasr.metrics.compute_acc": fake_acc,
        "funasr.register": fake_reg,
        "funasr.train_utils": fake_tu,
        "funasr.train_utils.device_funcs": fake_df,
        "funasr.utils": fake_utils,
        "funasr.utils.datadir_writer": fake_dw,
        "funasr.utils.load_utils": fake_lu,
        "transformers": fake_tf,
        "ctc": fake_ctc,
        "tools": fake_tools,
        "tools.utils": fake_tools_u,
    }.items():
        monkeypatch.setitem(sys.modules, k, v)

    spec = importlib.util.spec_from_file_location(
        "_test_funasr_nano_model", ROOT / "funasr_nano" / "model.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    to_calls = []
    gen_calls = []

    class _FakeLLM:
        config = types.SimpleNamespace(pad_token_id=0, eos_token_id=1)

        def __init__(self, dtype):
            self._param = types.SimpleNamespace(dtype=dtype)

        def parameters(self):
            return iter([self._param])

        def to(self, dtype):
            to_calls.append(dtype)
            self._param.dtype = dtype
            return self

        def generate(self, **kwargs):
            gen_calls.append(kwargs)
            return [[1, 2]]

    nano = mod.FunASRNano.__new__(mod.FunASRNano)
    nano.ctc_decoder = None
    nano.llm_dtype = "bf16"
    nano.llm = _FakeLLM("bf16")

    # inputs_embeds has length S=10, while batch attention_mask has length S+2=12
    embeds = _FakeTensor((1, 10, 64), dtype="bf16", device="cuda")
    batch = {"attention_mask": _FakeTensor((1, 12), dtype="int32", device="cuda")}
    contents = {"assistant": ["null"]}
    nano.inference_prepare = lambda *a, **kw: (embeds, contents, batch, None, {})

    tokenizer = types.SimpleNamespace(
        batch_decode=lambda ids, skip_special_tokens=True: ["hello world"]
    )
    results, _ = nano.inference_llm(
        data_in=[[]], key=["k1"], tokenizer=tokenizer, device="cuda"
    )

    assert results[0]["text"] == "hello world"
    # BUG-08: LLM stayed in bf16 with zero redundant .to() casts
    assert to_calls == []
    assert gen_calls[0]["inputs_embeds"].dtype == "bf16"
    # BUG-04: attention_mask sliced from (1, 12) to (1, 10) with torch.long
    assert gen_calls[0]["attention_mask"].shape == (1, 10)
    assert gen_calls[0]["attention_mask"].dtype == "int64"


# ── asr_funasr_nano.py ISO-639 -> Chinese language map & float32 clipping (BUG-30, BUG-40) ──


def test_asr_funasr_nano_prompt_language_map_and_float32_clipping(monkeypatch):
    class _FakeTensor:
        def __init__(self, arr):
            self.arr = arr

    class _FakeCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)
    fake_torch.inference_mode = lambda: _FakeCtx()
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    spec = importlib.util.spec_from_file_location(
        "_test_asr_funasr_nano", ROOT / "asr_funasr_nano.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # ISO-639 -> Chinese prompt mapping
    assert mod._map_prompt_language("zh") == "中文"
    assert mod._map_prompt_language("zh-TW") == "中文"
    assert mod._map_prompt_language("en") == "英文"
    assert mod._map_prompt_language("ja") == "日文"
    assert mod._map_prompt_language("ko") == "韩文"
    assert mod._map_prompt_language("yue") == "粤语"
    assert mod._map_prompt_language("vi") == "越南语"
    assert mod._map_prompt_language("auto") is None
    assert mod._map_prompt_language(None) is None

    # Direct float32 clipped tensor transcription (no temp WAV) + ISO output language
    seen = {}

    class _FakeAutoModel:
        def generate(self, **kwargs):
            seen.update(kwargs)
            return [{"text": "こんにちは"}]

    eng = mod.FunASRNanoEngine.__new__(mod.FunASRNanoEngine)
    eng._model = _FakeAutoModel()
    eng._device = "cuda:0"
    eng.language = "ja"

    loud_audio = np.array([-2.5, -0.5, 0.0, 0.5, 3.2], dtype=np.float32)
    res = eng.transcribe(loud_audio)

    assert res == {"text": "こんにちは", "language": "ja", "language_name": "ja"}
    assert seen["language"] == "日文"
    assert seen["llm_dtype"] == "bf16"
    passed_tensor = seen["input"][0]
    assert isinstance(passed_tensor, _FakeTensor)
    assert passed_tensor.arr.dtype == np.float32
    assert passed_tensor.arr.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(passed_tensor.arr, [-1.0, -0.5, 0.0, 0.5, 1.0])
