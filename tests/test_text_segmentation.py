"""Direct unit tests for text_segmentation.py (pure, zero PyQt6/torch deps)."""

from __future__ import annotations

import pytest

import text_segmentation as ts


class TestLanguageNormalization:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("今日はいい天気ですね", "ja"),
            ("カタカナのテスト", "ja"),
            ("안녕하세요 반갑습니다", "ko"),
            ("今天天氣很好。", "zh"),
            ("Hello world!", "en"),
            ("12345", "en"),
        ],
    )
    def test_infer_segmenter_lang(self, text, expected):
        assert ts.infer_segmenter_lang(text) == expected

    @pytest.mark.parametrize(
        ("lang", "text", "expected"),
        [
            ("zh", "", "zh"),
            ("zh-TW", "", "zh"),
            ("zh-Hant", "", "zh"),
            ("zh_HK", "", "zh"),
            ("yue", "", "zh"),
            ("ja-JP", "", "ja"),
            ("en-US", "", "en"),
            ("ko-KR", "", "ko"),
            ("auto", "今日は雨です。", "ja"),
            ("unknown", "오늘 날씨가 좋아요.", "ko"),
            ("", "今天下雨了。", "zh"),
            (None, "Hello there.", "en"),
            ("auto", "", "en"),
            ("xx-YY", "", "en"),
        ],
    )
    def test_normalize_yasbd_lang(self, lang, text, expected):
        assert ts.normalize_yasbd_lang(lang, text) == expected


class TestSplitSentences:
    def test_empty_and_whitespace(self):
        assert ts.split_sentences("") == []
        assert ts.split_sentences("   \t\n ") == []

    def test_japanese_period_and_comma_fallback(self):
        parts = ts.split_sentences("今日はいい天気ですね。散歩に行きましょう。", lang="ja")
        assert [p.strip() for p in parts] == ["今日はいい天気ですね。", "散歩に行きましょう。"]

        # Long unsplit Japanese sentence (>25 chars) splits on CJK ideographic comma '、'
        long_ja = "今日は朝からずっと雨が降っていて本当に寒かったので、家にいることにしました"
        comma_parts = ts.split_sentences(long_ja, lang="ja")
        assert len(comma_parts) == 2
        assert comma_parts[0].endswith("、")
        assert comma_parts[1] == "家にいることにしました"

    def test_chinese_simplified_and_traditional_with_fullwidth_comma_fallback(self):
        zh_parts = ts.split_sentences("今天天气不错。我们出去散步吧！", lang="zh")
        assert [p.strip() for p in zh_parts] == ["今天天气不错。", "我们出去散步吧！"]

        zhtw_parts = ts.split_sentences("今天天氣不錯。我們出去散步吧！", lang="zh-TW")
        assert [p.strip() for p in zhtw_parts] == ["今天天氣不錯。", "我們出去散步吧！"]

        # Long unsplit Traditional Chinese sentence (>25 chars) splits on full-width comma '，'
        long_zhtw = "這場直播的翻譯延遲已經降到一秒以內了，大家現在看起來應該很流暢"
        comma_parts = ts.split_sentences(long_zhtw, lang="zh-TW")
        assert len(comma_parts) == 2
        assert comma_parts[0].endswith("，")
        assert "大家現在" in comma_parts[1]

    def test_english_abbreviations_and_long_comma_fallback(self):
        parts = ts.split_sentences(
            "Mr. Smith paid 3.5 dollars. Dr. Lee disagreed.", lang="en"
        )
        assert [p.strip() for p in parts] == [
            "Mr. Smith paid 3.5 dollars.",
            "Dr. Lee disagreed.",
        ]

        long_en = (
            "When the stream runs continuously for several hours without any pause, "
            "we still want low latency subtitles"
        )
        comma_parts = ts.split_sentences(long_en, lang="en")
        assert len(comma_parts) == 2
        assert comma_parts[0].endswith(",")
        assert comma_parts[1].startswith("we still want")

    def test_korean_sentence_splitting(self):
        parts = ts.split_sentences("오늘 날씨가 정말 좋네요. 같이 산책할까요?", lang="ko")
        assert [p.strip() for p in parts] == ["오늘 날씨가 정말 좋네요.", "같이 산책할까요?"]

    def test_custom_cache_isolated_from_global_cache(self):
        local_cache: dict = {}
        seg = ts.get_segmenter("ja-JP", cache=local_cache)
        assert "ja" in local_cache
        assert ts.get_segmenter("ja", cache=local_cache) is seg


class TestShortUtteranceOverlapAndNoise:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("嗯", True),
            ("はい", True),
            ("네。", True),
            ("真的假的？", False),
            ("すごい！", False),
            ("ok yeah", True),
            ("uh huh!", True),
            ("Hello everyone", False),
        ],
    )
    def test_is_short_utterance(self, text, expected):
        assert ts.is_short_utterance(text) is expected

    def test_strip_committed_overlap_exact_case_insensitive_and_thresholds(self):
        # Exact suffix/prefix overlap (case-insensitive)
        assert (
            ts.strip_committed_overlap(
                "world and more text", "Hello World"
            )
            == "and more text"
        )
        # CJK overlap
        assert (
            ts.strip_committed_overlap("天氣很好，我們出去玩", "今天天氣很好")
            == "，我們出去玩"
        )
        # Full overlap returns empty string
        assert ts.strip_committed_overlap("hello", "say hello") == ""
        # Overlap shorter than min_overlap=3 is NOT stripped
        assert ts.strip_committed_overlap("lo world", "hello") == "lo world"
        # Trailing whitespace on committed_tail handled
        assert ts.strip_committed_overlap("world next", "hello world   ") == "next"
        # Empty inputs
        assert ts.strip_committed_overlap("hello", "") == "hello"
        assert ts.strip_committed_overlap("", "hello") == ""

    @pytest.mark.parametrize(
        ("text", "duration", "expected"),
        [
            (None, 0.0, True),
            ("", 0.0, True),
            ("   ", 0.5, True),
            ("。。。！？", 1.0, True),
            ("...", 0.5, True),
            ("嗯", 2.0, True),
            ("ah!", 2.5, True),
            ("嗯", 1.2, False),
            ("Hello there", 3.5, False),
            ("今天天氣非常好", 4.0, False),
        ],
    )
    def test_is_noise_text(self, text, duration, expected):
        assert ts.is_noise_text(text, duration) is expected

    def test_leading_underscore_aliases_match_public_functions(self):
        assert ts._infer_segmenter_lang is ts.infer_segmenter_lang
        assert ts._normalize_yasbd_lang is ts.normalize_yasbd_lang
        assert ts._get_segmenter is ts.get_segmenter
        assert ts._split_sentences is ts.split_sentences
        assert ts._is_short_utterance is ts.is_short_utterance
        assert ts._strip_committed_overlap is ts.strip_committed_overlap
        assert ts._is_noise_text is ts.is_noise_text
