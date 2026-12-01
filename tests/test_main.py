from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src import main


class FakeWord:
    def __init__(self, word: str, start: float, end: float) -> None:
        self.word = word
        self.start = start
        self.end = end


class FakeSegment:
    def __init__(self, words: list[FakeWord]) -> None:
        self.words = words
        self.text = " ".join(word.word.strip() for word in words)


class FakeInfo:
    def __init__(self, language: str) -> None:
        self.language = language


class FakeModel:
    def __init__(self, words: list[str], language: str = "en") -> None:
        self.words = words
        self.language = language
        self.model_size_or_path = "fake"

    def transcribe(self, _audio: str, **_kwargs):
        items = [
            FakeWord(word, index * 0.5, index * 0.5 + 0.4)
            for index, word in enumerate(self.words)
        ]
        return [FakeSegment(items)], FakeInfo(self.language)


def fake_export(_source: Path, output_path: Path, start=None, duration=None) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_bytes(b"RIFF")


def run_continuous(
    words: list[str],
    targets: list[str] | None = None,
    language: str = "en",
    speaker: str = "speaker_001",
    prefix: str | None = None,
) -> tuple[main.ProcessResult, Path, Path]:
    temp = Path(tempfile.mkdtemp())
    source = temp / "input" / "audio" / "english" / "speaker_001" / "recording_001.wav"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    output_root = temp / "output" / "audio"
    metadata_root = temp / "output" / "metadata"
    model = FakeModel(words, language)
    with patch.object(main, "run_ffmpeg", side_effect=fake_export):
        result = main.process_file(
            source=source,
            mode="continuous",
            model=model,
            output_audio_root=output_root,
            metadata_root=metadata_root,
            next_id=1,
            language=language,
            grade_level="Kindergarten",
            speaker_id=speaker,
            target_words=targets,
            padding=0.08,
        )
    return result, output_root, metadata_root


class LanguageAndSpeakerTests(unittest.TestCase):
    def test_language_detection_from_directories(self) -> None:
        english = Path("input/audio/english/speaker_001/recording_001.wav")
        tagalog = Path("input/audio/tagalog/speaker_001/recording_001.wav")
        self.assertEqual(main.infer_language(english), "en")
        self.assertEqual(main.infer_language(tagalog), "tl")

    def test_speaker_detection_from_directory(self) -> None:
        path = Path("input/audio/english/speaker_042/recording_001.wav")
        self.assertEqual(main.infer_speaker(path), "speaker_042")

    def test_nested_directory_scanning(self) -> None:
        temp = Path(tempfile.mkdtemp())
        nested = temp / "english" / "speaker_001" / "deeper"
        nested.mkdir(parents=True)
        (nested / "recording_001.wav").write_bytes(b"x")
        (nested / "recording_002.MP3").write_bytes(b"x")
        (nested / "notes.txt").write_text("ignore")
        files = main.find_audio_files(temp)
        self.assertEqual({path.name for path in files},
                         {"recording_001.wav", "recording_002.MP3"})


class ExtractionTests(unittest.TestCase):
    def test_single_target_word(self) -> None:
        result, output_root, _ = run_continuous(
            ["The", "dog", "is", "on", "top", "of", "the", "shed"], ["shed"]
        )
        self.assertEqual(result.detected_count, 8)
        self.assertEqual(result.exported_count, 1)
        self.assertEqual(result.entries[0]["word"], "shed")
        self.assertEqual(result.entries[0]["audio_file"],
                         "english/speaker_001/recording_001/shed.wav")
        self.assertTrue((output_root / "english" / "speaker_001"
                         / "recording_001" / "shed.wav").exists())

    def test_multiple_target_words(self) -> None:
        result, _, _ = run_continuous(["The", "dog", "and", "shed"], ["dog", "shed"])
        self.assertEqual([entry["word"] for entry in result.entries], ["dog", "shed"])

    def test_case_insensitive_matching(self) -> None:
        result, _, _ = run_continuous(["Shed,"], ["SHED"])
        self.assertEqual(result.exported_count, 1)
        self.assertEqual(result.entries[0]["transcription"], "Shed,")
        self.assertEqual(result.entries[0]["word"], "shed")

    def test_repeated_word_occurrences(self) -> None:
        result, _, _ = run_continuous(["the", "dog", "the", "the"], ["the"])
        filenames = [Path(entry["audio_file"]).name for entry in result.entries]
        self.assertEqual(filenames, ["the.wav", "the_02.wav", "the_03.wav"])

    def test_no_target_extracts_all_words(self) -> None:
        result, _, _ = run_continuous(["one", "two", "three"], None)
        self.assertEqual(result.exported_count, 3)
        self.assertEqual([entry["word"] for entry in result.entries],
                         ["one", "two", "three"])

    def test_missing_target_word_is_reported(self) -> None:
        result, _, _ = run_continuous(["dog"], ["cat"])
        self.assertEqual(result.exported_count, 0)
        self.assertEqual(result.missing_targets, ["cat"])
        self.assertTrue(any("not found" in warning for warning in result.warnings))


class SingleModeCompatTests(unittest.TestCase):
    def test_single_mode_exports_whole_recording(self) -> None:
        temp = Path(tempfile.mkdtemp())
        source = temp / "input" / "audio" / "english" / "speaker_001" / "recording_001.wav"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"source")
        output_root = temp / "output" / "audio"
        metadata_root = temp / "output" / "metadata"
        model = FakeModel(["dog"], "en")
        with patch.object(main, "run_ffmpeg", side_effect=fake_export):
            result = main.process_file(
                source=source,
                mode="single",
                model=model,
                output_audio_root=output_root,
                metadata_root=metadata_root,
                next_id=1,
                language="en",
                grade_level="Kindergarten",
                speaker_id="speaker_001",
                target_words=["dog"],
                padding=0.08,
            )
        self.assertEqual(result.exported_count, 1)
        self.assertEqual(result.entries[0]["word"], "dog")
        self.assertEqual(result.entries[0]["audio_file"],
                         "english/speaker_001/recording_001/dog.wav")


class FilenameTests(unittest.TestCase):
    def test_filename_sanitization(self) -> None:
        self.assertEqual(main.sanitize_filename('"Hello,"'), "hello")
        self.assertEqual(main.sanitize_filename("rock'n'roll"), "rock'n'roll")
        self.assertEqual(main.sanitize_filename("a/b"), "ab")
        self.assertEqual(main.sanitize_filename("..."), "clip")

    def test_filename_collision_prevention(self) -> None:
        temp = Path(tempfile.mkdtemp())
        (temp / "dog.wav").write_bytes(b"existing")
        name, collision = main.unique_filename(temp, "dog", set())
        self.assertTrue(collision)
        self.assertEqual(name, "dog_02.wav")


class MetadataTests(unittest.TestCase):
    def test_separate_language_folders(self) -> None:
        english, _, _ = run_continuous(["dog"], ["dog"], language="en")
        tagalog, _, _ = run_continuous(["aso"], ["aso"], language="tl")
        self.assertEqual(english.language_folder, "english")
        self.assertEqual(tagalog.language_folder, "tagalog")
        self.assertEqual(english.language_name, "English")
        self.assertEqual(tagalog.language_name, "Filipino")
        self.assertEqual(english.entries[0]["language"], "English")
        self.assertEqual(tagalog.entries[0]["language"], "Filipino")

    def test_globally_unique_ids_across_metadata_files(self) -> None:
        temp = Path(tempfile.mkdtemp())
        (temp / "english").mkdir()
        (temp / "tagalog").mkdir()
        (temp / "english" / "dataset.json").write_text(
            json.dumps([{"id": "WR001"}]), encoding="utf-8"
        )
        (temp / "tagalog" / "dataset.json").write_text(
            json.dumps([{"id": "WR010"}]), encoding="utf-8"
        )
        entries = main.load_all_entries(temp)
        self.assertEqual(main.next_dataset_id(entries), 11)

    def test_existing_dataset_preserved_and_ids_continue(self) -> None:
        temp = Path(tempfile.mkdtemp())
        source = temp / "input" / "audio" / "english" / "speaker_001" / "recording_001.wav"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"source")
        dataset = temp / "output" / "metadata" / "english" / "dataset.json"
        dataset.parent.mkdir(parents=True)
        existing = {
            "id": "WR005",
            "word": "old",
            "language": "English",
            "grade_level": "Kindergarten",
            "audio_file": "english/speaker_001/old/old.wav",
            "transcription": "old",
            "speaker_id": "speaker_001",
            "pronunciation": None,
        }
        dataset.write_text(json.dumps([existing]), encoding="utf-8")
        model = FakeModel(["dog"], "en")
        previous_cwd = Path.cwd()
        try:
            import os
            os.chdir(temp)
            argv = ["main.py", "--mode", "continuous", "--input", str(source)]
            with patch.object(sys, "argv", argv), \
                    patch.object(main, "WhisperModel", lambda *args, **kwargs: model), \
                    patch.object(main, "run_ffmpeg", side_effect=fake_export), \
                    redirect_stdout(io.StringIO()):
                main.main()
        finally:
            os.chdir(previous_cwd)
        saved = json.loads(dataset.read_text(encoding="utf-8"))
        self.assertEqual(saved[0]["id"], "WR005")
        self.assertEqual(saved[1]["id"], "WR006")
        self.assertEqual(saved[1]["word"], "dog")


if __name__ == "__main__":
    unittest.main()
