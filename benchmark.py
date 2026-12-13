import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import BadRequestError, UnprocessableEntityError

from translator import (
    build_chat_request_kwargs,
    extract_json_translation,
    make_openai_client,
    resolve_thinking_style,
)

BENCH_SENTENCES = {
    "ja": [
        "こんにちは、今日はいい天気ですね。",
        "この映画はとても面白かったです。",
        "明日の会議は何時からですか？",
        "日本の桜は本当に美しいですね。",
        "新しいレストランに行ってみましょう。",
    ],
    "en": [
        "Hello, the weather is nice today.",
        "That movie was really interesting.",
        "What time does tomorrow's meeting start?",
        "The cherry blossoms in Japan are truly beautiful.",
        "Let's try going to the new restaurant.",
    ],
    "zh": [
        "你好，今天天气真不错。",
        "那部电影真的很有意思。",
        "明天的会议几点开始？",
        "日本的樱花真的很美丽。",
        "我们去试试那家新餐厅吧。",
    ],
    "ko": [
        "안녕하세요, 오늘 날씨가 좋네요.",
        "그 영화 정말 재미있었어요.",
        "내일 회의는 몇 시부터인가요?",
        "일본의 벚꽃은 정말 아름답네요.",
        "새로운 레스토랑에 가볼까요?",
    ],
    "fr": [
        "Bonjour, il fait beau aujourd'hui.",
        "Ce film était vraiment intéressant.",
        "À quelle heure commence la réunion demain?",
        "Les cerisiers en fleurs au Japon sont magnifiques.",
        "Allons essayer le nouveau restaurant.",
    ],
    "de": [
        "Hallo, heute ist schönes Wetter.",
        "Der Film war wirklich interessant.",
        "Um wie viel Uhr beginnt das Meeting morgen?",
        "Die Kirschblüten in Japan sind wunderschön.",
        "Lass uns das neue Restaurant ausprobieren.",
    ],
}


def _resolve_sentences(source_lang: str) -> list[str]:
    if source_lang in BENCH_SENTENCES:
        return BENCH_SENTENCES[source_lang]
    base = str(source_lang or "").replace("_", "-").split("-")[0].lower()
    return BENCH_SENTENCES.get(base, BENCH_SENTENCES["en"])


def _model_thinking_style(m: dict) -> str:
    style = m.get("thinking_style")
    if style is None:
        style = "auto" if m.get("no_think", True) else "off"
    return resolve_thinking_style(style, m.get("api_base"), m.get("model"))


def run_benchmark(models, source_lang, target_lang, timeout_s, prompt, result_callback):
    """Run benchmark in a background thread. Calls result_callback(str) for each output line."""
    sentences = _resolve_sentences(source_lang)
    rounds = len(sentences)

    result_callback(
        f"Testing {len(models)} model(s) x {rounds} rounds  |  "
        f"timeout={timeout_s}s  |  {source_lang} -> {target_lang}\n"
        f"{'=' * 60}\n"
    )

    def _test_model(m):
        name = m["name"]
        lines = [f"Model: {name}", f"  {'─' * 50}"]
        thinking_style = _model_thinking_style(m)
        overrides = m.get("overrides")
        extra_body = m.get("extra_body")
        json_response = bool(m.get("json_response", False))
        use_streaming = bool(m.get("streaming", True))
        model_prompt = prompt
        if json_response and "json" not in model_prompt.lower():
            model_prompt = (
                f'{model_prompt}\nRespond in JSON format: {{"t": "translated text"}}'
            )

        client = None
        try:
            client = make_openai_client(
                m["api_base"],
                m.get("api_key", ""),
                proxy=m.get("proxy", "none"),
                timeout=timeout_s,
            )
            ttfts = []
            totals = []

            def _call_sync(messages):
                sync_kwargs = build_chat_request_kwargs(
                    model=m["model"],
                    messages=messages,
                    max_tokens=256,
                    temperature=0.3,
                    overrides=overrides,
                    thinking_style=thinking_style,
                    extra_body=extra_body,
                    json_response=json_response,
                    stream=False,
                )
                t0 = time.perf_counter()
                resp = client.chat.completions.create(**sync_kwargs)
                total_ms = (time.perf_counter() - t0) * 1000
                content = None
                if resp.choices and resp.choices[0].message:
                    content = resp.choices[0].message.content
                return total_ms, total_ms, (content or "").strip()

            def _call_streaming(messages):
                stream_kwargs = build_chat_request_kwargs(
                    model=m["model"],
                    messages=messages,
                    max_tokens=256,
                    temperature=0.3,
                    overrides=overrides,
                    thinking_style=thinking_style,
                    extra_body=extra_body,
                    json_response=json_response,
                    stream=True,
                )
                t0 = time.perf_counter()
                deadline = t0 + timeout_s if timeout_s else None
                stream = client.chat.completions.create(**stream_kwargs)
                ttft = None
                chunks = []
                with stream:
                    for chunk in stream:
                        if deadline is not None and time.perf_counter() > deadline:
                            raise TimeoutError(
                                f"Benchmark exceeded {timeout_s}s total timeout"
                            )
                        if not chunk.choices:
                            continue
                        delta = chunk.choices[0].delta
                        if delta and delta.content:
                            if ttft is None:
                                ttft = (time.perf_counter() - t0) * 1000
                            chunks.append(delta.content)
                total_ms = (time.perf_counter() - t0) * 1000
                if ttft is None:
                    ttft = total_ms
                return ttft, total_ms, "".join(chunks).strip()

            for i, text in enumerate(sentences):
                if m.get("no_system_role"):
                    messages = [{"role": "user", "content": f"{model_prompt}\n{text}"}]
                else:
                    messages = [
                        {"role": "system", "content": model_prompt},
                        {"role": "user", "content": text},
                    ]
                if use_streaming:
                    try:
                        ttft, total_ms, result_text = _call_streaming(messages)
                    except (BadRequestError, UnprocessableEntityError):
                        ttft, total_ms, result_text = _call_sync(messages)
                        use_streaming = False
                else:
                    ttft, total_ms, result_text = _call_sync(messages)

                if json_response:
                    result_text = extract_json_translation(result_text)

                ttfts.append(ttft)
                totals.append(total_ms)
                lines.append(
                    f"  Round {i + 1}: {total_ms:7.0f}ms "
                    f"(TTFT {ttft:6.0f}ms) | {result_text[:60]}"
                )

            avg_total = statistics.mean(totals)
            std_total = statistics.stdev(totals) if len(totals) > 1 else 0
            avg_ttft = statistics.mean(ttfts)
            std_ttft = statistics.stdev(ttfts) if len(ttfts) > 1 else 0
            lines.append(
                f"  Avg: {avg_total:.0f}ms \u00b1 {std_total:.0f}ms  "
                f"(TTFT: {avg_ttft:.0f}ms \u00b1 {std_ttft:.0f}ms)"
            )

            result_callback("\n".join(lines))
            return {
                "name": name,
                "avg_ttft": avg_ttft,
                "std_ttft": std_ttft,
                "avg_total": avg_total,
                "std_total": std_total,
                "error": None,
            }

        except Exception as e:
            err_msg = str(e).split("\n")[0][:120]
            lines.append(f"  FAILED: {err_msg}")
            result_callback("\n".join(lines))
            return {
                "name": name,
                "avg_ttft": 0,
                "std_ttft": 0,
                "avg_total": 0,
                "std_total": 0,
                "error": err_msg,
            }
        finally:
            if client is not None:
                close_fn = getattr(client, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

    def _run_all():
        results = []
        with ThreadPoolExecutor(max_workers=max(1, len(models))) as pool:
            futures = {pool.submit(_test_model, m): m for m in models}
            for fut in as_completed(futures):
                results.append(fut.result())

        ok = [r for r in results if not r["error"]]
        ok.sort(key=lambda r: r["avg_ttft"])
        result_callback(f"\n{'=' * 60}")
        result_callback("Ranking by Avg TTFT:")
        for i, r in enumerate(ok):
            result_callback(
                f"  #{i + 1}  TTFT {r['avg_ttft']:6.0f}ms \u00b1 {r['std_ttft']:4.0f}ms  "
                f"Total {r['avg_total']:6.0f}ms \u00b1 {r['std_total']:4.0f}ms  "
                f"{r['name']}"
            )
        failed = [r for r in results if r["error"]]
        for r in failed:
            result_callback(f"  FAIL  {r['name']}: {r['error']}")
        result_callback("__DONE__")

    threading.Thread(target=_run_all, daemon=True).start()
