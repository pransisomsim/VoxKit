from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
LANGUAGE_NAMES = {
    "en": "English",
    "tl": "Filipino",
    "fil": "Filipino",
}


def run_ffmpeg(input_path: Path, output_path: Path, start: float | None = None,
               duration: float | None = None) -> None:
    """Convert/export audio as mono 16 kHz PCM WAV."""
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if start is not None:
        command += ["-ss", f"{start:.3f}"]
    command += ["-i", str(input_path)]
    if duration is not None:
        command += ["-t", f"{duration:.3f}"]
    command += ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(output_path)]
    subprocess.run(command, check=True)


def clean_word(token: str) -> str:
    """Remove surrounding punctuation while preserving apostrophes and hyphens."""
    return re.sub(r"^[^\w]+|[^\w]+$", "", token, flags=re.UNICODE).strip()


def language_name(code: str | None, override: str | None) -> str:
    if override and override != "auto":
        return {"en": "English", "tl": "Filipino", "fil": "Filipino"}.get(
            override, override
        )
    if not code:
        return "Unknown"
    return LANGUAGE_NAMES.get(code.lower(), code)


def next_dataset_id(entries: list[dict[str, Any]]) -> int:
    highest = 0
    for entry in entries:
        match = re.fullmatch(r"WR(\d+)", str(entry.get("id", "")))
        if match:
            highest = max(highest, int(match.group(1)))
    return highest + 1


def load_dataset(dataset_path: Path) -> list[dict[str, Any]]:
    if not dataset_path.exists():
        return []
    with dataset_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError(f"{dataset_path} must contain a JSON array.")
    return data


def transcribe(model: WhisperModel, audio_path: Path, language: str | None):
    kwargs = {
        "beam_size": 1,
        "word_timestamps": True,
        "vad_filter": True,
    }
    if language and language != "auto":
        kwargs["language"] = language
    segments, info = model.transcribe(str(audio_path), **kwargs)
    # faster-whisper returns a generator; consume it before leaving this function.
    return list(segments), info


def make_entry(entry_id: int, word: str, lang: str, grade_level: str,
               audio_file: str, transcription: str, speaker_id: str,
               start: float | None = None, end: float | None = None) -> dict[str, Any]:
    entry = {
        "id": f"WR{entry_id:03d}",
        "word": word,
        "language": lang,
        "grade_level": grade_level,
        "audio_file": audio_file,
        "transcription": transcription,
        "speaker_id": speaker_id,
        "pronunciation": None,
    }
    # Keep source timing so every generated clip can be traced to the original recording.
    if start is not None and end is not None:
        entry["start_time"] = round(start, 3)
        entry["end_time"] = round(end, 3)
    return entry


def process_file(
    source: Path,
    mode: str,
    model: WhisperModel,
    output_audio: Path,
    entries: list[dict[str, Any]],
    next_id: int,
    language: str,
    grade_level: str,
    speaker_id: str,
    expected_word: str | None,
    padding: float,
) -> int:
    print(f"\nProcessing: {source.name}")
    segments, info = transcribe(model, source, language)
    detected_language = language_name(info.language, language)
    full_text = " ".join(segment.text.strip() for segment in segments).strip()
    if not full_text:
        print("  Skipped: no speech detected.")
        return next_id

    print(f"  Detected language: {detected_language} ({info.language})")
    print(f"  Transcript: {full_text}")

    if mode == "single":
        # In single mode the whole source recording is one sample.
        output_name = f"{source.stem}_{next_id:03d}.wav"
        output_path = output_audio / output_name
        run_ffmpeg(source, output_path)
        word = expected_word.strip() if expected_word else clean_word(full_text)
        entries.append(make_entry(
            next_id, word, detected_language, grade_level, output_name,
            full_text, speaker_id
        ))
        print(f"  Exported one sample: {output_name}")
        return next_id + 1

    created = 0
    for segment in segments:
        for item in (segment.words or []):
            token = clean_word(item.word)
            if not token or item.start is None or item.end is None:
                continue
            start = max(0.0, float(item.start) - padding)
            end = max(start + 0.05, float(item.end) + padding)
            output_name = f"{source.stem}_{next_id:04d}_{created + 1:03d}.wav"
            output_path = output_audio / output_name
            try:
                run_ffmpeg(source, output_path, start=start, duration=end - start)
            except subprocess.CalledProcessError:
                print(f"  Warning: could not export segment for {token!r}; skipped.")
                continue

            entries.append(make_entry(
                next_id, token, detected_language, grade_level, output_name,
                token, speaker_id, start, end
            ))
            next_id += 1
            created += 1

    print(f"  Exported {created} word clips.")
    if created == 0:
        print("  No word timestamps returned. Try another recording/model or inspect the audio.")
    return next_id


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe recordings and create word-level speech datasets."
    )
    parser.add_argument("--mode", choices=["single", "continuous"], required=True,
                        help="single: one recording is one target; continuous: split into words")
    parser.add_argument("--input", default="input/audio", help="Audio file or folder")
    parser.add_argument("--language", default="auto",
                        help="auto, en, or tl (Tagalog/Filipino)")
    parser.add_argument("--model", default="tiny", choices=["tiny", "base", "small"],
                        help="Whisper model size; tiny is recommended for low-RAM CPUs")
    parser.add_argument("--grade-level", default="Kindergarten")
    parser.add_argument("--speaker-id", default="speaker_001")
    parser.add_argument("--word", default=None,
                        help="Expected target word for --mode single (optional)")
    parser.add_argument("--padding", type=float, default=0.08,
                        help="Seconds added before/after each word in continuous mode")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_audio = Path("output/audio")
    metadata_dir = Path("output/metadata")
    dataset_path = metadata_dir / "dataset.json"
    output_audio.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    if input_path.is_file():
        files = [input_path] if input_path.suffix.lower() in SUPPORTED_EXTENSIONS else []
    elif input_path.is_dir():
        files = sorted(
            path for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    else:
        files = []

    if not files:
        raise SystemExit(f"No supported audio files found at: {input_path}")

    entries = load_dataset(dataset_path)
    next_id = next_dataset_id(entries)

    print(f"Loading Whisper model '{args.model}' on CPU (int8)...")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    for source in files:
        next_id = process_file(
            source=source,
            mode=args.mode,
            model=model,
            output_audio=output_audio,
            entries=entries,
            next_id=next_id,
            language=args.language,
            grade_level=args.grade_level,
            speaker_id=args.speaker_id,
            expected_word=args.word,
            padding=max(0.0, args.padding),
        )

    with dataset_path.open("w", encoding="utf-8") as file:
        json.dump(entries, file, ensure_ascii=False, indent=2)

    print(f"\nDone. Dataset now contains {len(entries)} entries.")
    print(f"Metadata: {dataset_path}")
    print(f"Audio clips: {output_audio}")


if __name__ == "__main__":
    main()
