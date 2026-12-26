import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock


def _load_make_subtitles():
    path = Path(__file__).resolve().parents[1] / "whisper_timestamped" / "make_subtitles.py"
    spec = importlib.util.spec_from_file_location("make_subtitles", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_subtitles = _load_make_subtitles()
split_long_segments = make_subtitles.split_long_segments


def _segment(words, text=None):
    return {
        "text": text if text is not None else "".join(word["text"] for word in words),
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "words": words,
    }


def _word(text, start, end):
    return {"text": text, "start": start, "end": end}


class SplitLongSegmentsTest(unittest.TestCase):
    def test_no_space_keeps_the_character_after_punctuation(self):
        segment = _segment([
            _word("ab.", 0.0, 1.0),
            _word("cd", 1.0, 2.0),
        ])
        got = split_long_segments([segment], max_length=3, use_space=False)
        self.assertEqual([part["text"] for part in got], ["ab.", "cd"])
        self.assertEqual(got[1]["start"], 1.0)

    def test_japanese_keeps_the_character_after_punctuation(self):
        segment = _segment([
            _word("こんにちは。", 0.0, 1.0),
            _word("元気", 1.0, 2.0),
        ])
        got = split_long_segments([segment], max_length=6, use_space=False)
        self.assertEqual([part["text"] for part in got], ["こんにちは。", "元気"])

    def test_no_space_multiple_cuts(self):
        segment = _segment([
            _word("ab。", 0.0, 1.0),
            _word("cd。", 1.0, 2.0),
            _word("ef", 2.0, 3.0),
        ])
        got = split_long_segments([segment], max_length=3, use_space=False)
        self.assertEqual([part["text"] for part in got], ["ab。", "cd。", "ef"])

    def test_space_still_splits_after_punctuation(self):
        segment = _segment(
            [
                _word("ab.", 0.0, 1.0),
                _word("cd", 1.0, 2.0),
            ],
            text="ab. cd",
        )
        got = split_long_segments([segment], max_length=4, use_space=True)
        self.assertEqual([part["text"] for part in got], ["ab.", "cd"])


class LanguageTest(unittest.TestCase):
    def _make_srt(self, transcript, max_length):
        with tempfile.TemporaryDirectory() as folder:
            output = os.path.join(folder, "output.srt")
            argv = ["make_subtitles", str(transcript), output, "--max_length", str(max_length)]
            with mock.patch("sys.argv", argv):
                make_subtitles.cli()
            return Path(output).read_text(encoding="utf-8")

    def test_language_name_gives_the_same_subtitles_as_its_code(self):
        # Same audio, with the language detected ("ja") and given as an option ("Japanese")
        expected = Path(__file__).resolve().parent / "expected" / "tiny_auto"
        detected = self._make_srt(expected / "japanese.mp3.words.json", max_length=20)
        given = self._make_srt(expected / "jp_japanese.mp3.words.json", max_length=20)
        self.assertIn("いきます 入室タブでの最図免証記が実際と\n", detected)
        self.assertEqual(given, detected)

    def test_languages_without_space(self):
        for language in ["zh", "Chinese", "Mandarin", "yue", "Cantonese", "ja", "Japanese", "th", "Thai",
                         "lo", "Lao", "my", "Myanmar", "Burmese"]:
            self.assertFalse(make_subtitles.should_use_space(language), language)
        for language in ["en", "English", "fr", "French", "ko", "Korean"]:
            self.assertTrue(make_subtitles.should_use_space(language), language)


if __name__ == "__main__":
    unittest.main()
