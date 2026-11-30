from __future__ import annotations

import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import main
from src.transcriber import TranscriptionResult


class FakeWord:
    def __init__(self, word: str, start: float, end: float) -> None:
        self.word = word
        self.start = start
        self.end = end


class FakeSegment:
    def __init__(self, words: list[FakeWord]) -> None:
        self.words = words
        self.text = " ".join(word.word.strip() for word in words)


def make_transcript(text: str, language: str = "en",
                    words: list[str] | None = None) -> TranscriptionResult:
    tokens = words or text.split()
    items = [FakeWord(token, index * 0.5, index * 0.5 + 0.4)
             for index, token in enumerate(tokens)]
    segment = FakeSegment(items)
    return TranscriptionResult(
        segments=[segment],
        info=SimpleNamespace(language=language),
        text=text,
        language_code=language,
        words=[(item.word, item.word.lower(), item.start, item.end) for item in items],
    )


def fake_export(_source: Path, output_path: Path, start=None, duration=None) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_bytes(b"RIFF")


def fake_record(output_path: Path, **_kwargs) -> float:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_bytes(b"RIFF")
    return 2.0


def fake_trim(_source: Path, output_path: Path, _start: float, _end: float) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_bytes(b"RIFF")


class RecordModeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = Path(tempfile.mkdtemp())
        self.input_root = self.temp / "input" / "audio"
        self.audio_root = self.temp / "output" / "audio"
        self.metadata_root = self.temp / "output" / "metadata"
        self.transcript = make_transcript("The dog is running")

    def _args(self, **overrides) -> Namespace:
        values = {
            "model": "tiny",
            "language": "auto",
            "device": None,
            "sample_rate": 16000,
            "speaker_id": None,
            "grade_level": "Kindergarten",
            "padding": 0.08,
        }
        values.update(overrides)
        return Namespace(**values)

    def _run(self, inputs: list[str], args: Namespace | None = None,
             transcript: TranscriptionResult | None = None) -> None:
        device = SimpleNamespace(index=0, name="Fake Mic", is_default=True)
        with patch.object(main, "DEFAULT_INPUT_AUDIO_ROOT", self.input_root), \
                patch.object(main, "DEFAULT_OUTPUT_AUDIO_ROOT", self.audio_root), \
                patch.object(main, "DEFAULT_METADATA_ROOT", self.metadata_root), \
                patch.object(main.recorder, "list_input_devices", return_value=[device]), \
                patch.object(main.recorder, "default_input_name", return_value="Fake Mic"), \
                patch.object(main.recorder, "record_until_stop", side_effect=fake_record), \
                patch.object(main.transcriber, "load_model",
                             return_value=SimpleNamespace(model_size_or_path="fake")), \
                patch.object(main.transcriber, "transcribe_audio",
                             return_value=transcript or self.transcript), \
                patch.object(main, "run_ffmpeg", side_effect=fake_export), \
                patch.object(main, "trim_audio", side_effect=fake_trim), \
                patch("builtins.input", side_effect=inputs), \
                redirect_stdout(io.StringIO()):
            main.run_record_mode(args or self._args())

    def test_save_writes_recording_and_metadata(self) -> None:
        self._run(["1", "", "n"])
        recording = (self.input_root / "english" / "speaker_001"
                     / "the_dog_is_running.wav")
        self.assertTrue(recording.exists())
        dataset = self.metadata_root / "english" / "dataset.json"
        entries = json.loads(dataset.read_text(encoding="utf-8"))
        self.assertEqual([entry["word"] for entry in entries],
                         ["the", "dog", "is", "running"])
        self.assertEqual(entries[0]["audio_file"],
                         "english/speaker_001/the_dog_is_running/the.wav")
        self.assertTrue((self.audio_root / "english" / "speaker_001"
                         / "the_dog_is_running" / "the.wav").exists())

    def test_discard_does_not_save(self) -> None:
        self._run(["3", "n"])
        self.assertFalse(self.input_root.exists())
        self.assertFalse(self.metadata_root.exists())

    def test_quit_exits_without_saving(self) -> None:
        self._run(["7"])
        self.assertFalse(self.input_root.exists())
        self.assertFalse(self.metadata_root.exists())

    def test_record_again_replaces_recording(self) -> None:
        self._run(["2", "1", "", "n"])
        recordings = list(self.input_root.rglob("*.wav"))
        self.assertEqual(len(recordings), 1)
        self.assertEqual(recordings[0].name, "the_dog_is_running.wav")

    def test_manual_transcription_edit_controls_filename(self) -> None:
        self._run(["4", "The cat is sleeping", "1", "", "n"])
        self.assertTrue((self.input_root / "english" / "speaker_001"
                         / "the_cat_is_sleeping.wav").exists())

    def test_manual_language_change_uses_tagalog_folder(self) -> None:
        self._run(["5", "tl", "1", "", "n"])
        self.assertTrue((self.input_root / "tagalog" / "speaker_001"
                         / "the_dog_is_running.wav").exists())
        dataset = self.metadata_root / "tagalog" / "dataset.json"
        entries = json.loads(dataset.read_text(encoding="utf-8"))
        self.assertEqual(entries[0]["language"], "Filipino")

    def test_trim_then_save(self) -> None:
        self._run(["6", "0", "1", "1", "", "n"])
        self.assertTrue((self.input_root / "english" / "speaker_001"
                         / "the_dog_is_running.wav").exists())

    def test_word_selection_limits_extracted_clips(self) -> None:
        self._run(["1", "2", "n"])
        dataset = self.metadata_root / "english" / "dataset.json"
        entries = json.loads(dataset.read_text(encoding="utf-8"))
        self.assertEqual([entry["word"] for entry in entries], ["dog"])

    def test_duplicate_recording_filename_is_not_overwritten(self) -> None:
        existing_dir = self.input_root / "english" / "speaker_001"
        existing_dir.mkdir(parents=True)
        (existing_dir / "the_dog_is_running.wav").write_bytes(b"existing")
        self._run(["1", "", "n"])
        self.assertTrue((existing_dir / "the_dog_is_running.wav").exists())
        self.assertTrue((existing_dir / "the_dog_is_running_02.wav").exists())


class RecordingFilenameTests(unittest.TestCase):
    def test_generate_recording_filename_sanitizes_and_avoids_collisions(self) -> None:
        temp = Path(tempfile.mkdtemp())
        (temp / "hello_world.wav").write_bytes(b"x")
        name = main.generate_recording_filename('Hello, world!', temp)
        self.assertEqual(name, "hello_world_02.wav")

    def test_parse_word_selection_supports_ranges(self) -> None:
        self.assertEqual(main._parse_word_selection("1,3-5,3", 6), [1, 3, 4, 5])
        self.assertEqual(main._parse_word_selection("9", 6), [])


if __name__ == "__main__":
    unittest.main()
