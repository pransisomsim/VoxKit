from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
LANGUAGE_DIR_TO_CODE = {
    "english": "en",
    "en": "en",
    "tagalog": "tl",
    "filipino": "tl",
    "tl": "tl",
    "fil": "tl",
}
CODE_TO_LANGUAGE_NAME = {
    "en": "English",
    "tl": "Filipino",
    "fil": "Filipino",
}
CODE_TO_OUTPUT_DIR = {
    "en": "english",
    "tl": "tagalog",
    "fil": "tagalog",
}
DEFAULT_OUTPUT_AUDIO_ROOT = Path("output/audio")
DEFAULT_METADATA_ROOT = Path("output/metadata")
INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


@dataclass
class ProcessResult:
    next_id: int
    language_code: str | None
    language_folder: str
    language_name: str
    speaker_id: str
    entries: list[dict[str, Any]] = field(default_factory=list)
    detected_count: int = 0
    exported_count: int = 0
    output_dir: Path | None = None
    metadata_path: Path | None = None
    missing_targets: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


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


def normalize_token(token: str) -> str:
    """Case-insensitive comparison form for a recognized token."""
    return clean_word(token).casefold()


def normalize_language(value: str | None) -> str | None:
    """Map a CLI language value or directory name to a Whisper language code."""
    if not value:
        return None
    key = value.strip().lower()
    if key == "auto":
        return None
    return LANGUAGE_DIR_TO_CODE.get(key, key)


def language_name(code: str | None) -> str:
    if not code:
        return "Unknown"
    return CODE_TO_LANGUAGE_NAME.get(code.lower(), code)


def language_folder(code: str | None) -> str:
    if not code:
        return "unknown"
    lowered = code.lower()
    return CODE_TO_OUTPUT_DIR.get(lowered, sanitize_filename(lowered))


def find_language_dir(path: Path) -> Path | None:
    for parent in path.parents:
        if parent.name.lower() in LANGUAGE_DIR_TO_CODE:
            return parent
    return None


def infer_language(path: Path) -> str | None:
    language_dir = find_language_dir(path)
    if language_dir is None:
        return None
    return LANGUAGE_DIR_TO_CODE[language_dir.name.lower()]


def infer_speaker(path: Path) -> str | None:
    language_dir = find_language_dir(path)
    if language_dir is not None:
        try:
            relative = path.relative_to(language_dir)
        except ValueError:
            relative = None
        if relative is not None and len(relative.parts) >= 2:
            return relative.parts[0]
    for parent in path.parents:
        if re.fullmatch(r"speaker[_-]?\d+", parent.name, flags=re.IGNORECASE):
            return parent.name
    return None


def sanitize_filename(text: str) -> str:
    cleaned = clean_word(text)
    cleaned = INVALID_FILENAME_CHARS.sub("", cleaned)
    cleaned = cleaned.replace(" ", "_").strip(" ._-")
    return cleaned.lower() or "clip"


def safe_component(text: str) -> str:
    """Sanitize a directory component without changing its letter case."""
    cleaned = INVALID_FILENAME_CHARS.sub("", str(text)).strip(" .")
    return cleaned or "unknown"


def unique_filename(directory: Path, base: str, reserved: set[str]) -> tuple[str, bool]:
    """Return a non-colliding .wav filename and whether a collision was avoided."""
    normalized = sanitize_filename(base)
    candidate = f"{normalized}.wav"
    if candidate not in reserved and not (directory / candidate).exists():
        reserved.add(candidate)
        return candidate, False
    index = 2
    while True:
        candidate = f"{normalized}_{index:02d}.wav"
        if candidate not in reserved and not (directory / candidate).exists():
            reserved.add(candidate)
            return candidate, True
        index += 1


def find_audio_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in SUPPORTED_EXTENSIONS else []
    if input_path.is_dir():
        return sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    return []


def load_dataset(dataset_path: Path) -> list[dict[str, Any]]:
    if not dataset_path.exists():
        return []
    with dataset_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError(f"{dataset_path} must contain a JSON array.")
    return data


def iter_dataset_paths(metadata_root: Path) -> list[Path]:
    if not metadata_root.exists():
        return []
    return sorted(set(metadata_root.rglob("dataset.json")))


def load_all_entries(metadata_root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for dataset_path in iter_dataset_paths(metadata_root):
        entries.extend(load_dataset(dataset_path))
    return entries


def next_dataset_id(entries: list[dict[str, Any]]) -> int:
    highest = 0
    for entry in entries:
        match = re.fullmatch(r"WR(\d+)", str(entry.get("id", "")))
        if match:
            highest = max(highest, int(match.group(1)))
    return highest + 1


def metadata_path(metadata_root: Path, folder: str) -> Path:
    return metadata_root / folder / "dataset.json"


def write_dataset(dataset_path: Path, entries: list[dict[str, Any]]) -> None:
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    with dataset_path.open("w", encoding="utf-8") as file:
        json.dump(entries, file, ensure_ascii=False, indent=2)


def transcribe(model: WhisperModel, audio_path: Path, language: str | None):
    kwargs: dict[str, Any] = {
        "beam_size": 1,
        "word_timestamps": True,
        "vad_filter": True,
    }
    if language:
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


def _clip_bounds(index: int, words: list[tuple[str, str, float, float]],
                 padding: float) -> tuple[float, float]:
    _, _, start, end = words[index]
    left_padding = padding
    right_padding = padding
    if index > 0:
        previous_end = words[index - 1][3]
        left_padding = min(padding, max(0.0, (start - previous_end) / 2))
    if index + 1 < len(words):
        next_start = words[index + 1][2]
        right_padding = min(padding, max(0.0, (next_start - end) / 2))
    clipped_start = max(0.0, start - left_padding)
    clipped_end = max(clipped_start + 0.05, end + right_padding)
    return clipped_start, clipped_end


def process_file(
    source: Path,
    mode: str,
    model: WhisperModel,
    output_audio_root: Path,
    metadata_root: Path,
    next_id: int,
    language: str | None,
    grade_level: str,
    speaker_id: str,
    target_words: list[str] | None,
    padding: float,
) -> ProcessResult:
    targets = [normalize_token(word) for word in (target_words or []) if normalize_token(word)]
    segments, info = transcribe(model, source, language)
    detected_code = language or getattr(info, "language", None) or "unknown"
    detected_language = language_name(detected_code)
    folder = language_folder(detected_code)
    output_dir = output_audio_root / folder / safe_component(speaker_id) / safe_component(source.stem)
    meta_path = metadata_path(metadata_root, folder)

    result = ProcessResult(
        next_id=next_id,
        language_code=detected_code,
        language_folder=folder,
        language_name=detected_language,
        speaker_id=speaker_id,
        output_dir=output_dir,
        metadata_path=meta_path,
    )

    full_text = " ".join(segment.text.strip() for segment in segments).strip()
    print("\n" + "=" * 50)
    print("Speech Dataset Generator")
    print("=" * 50)
    print(f"\nLanguage: {detected_language}")
    print(f"Speaker: {speaker_id}")
    print(f"Source: {source.name}")
    print(f"Mode: {mode}")
    print(f"Model: {getattr(model, 'model_size_or_path', 'unknown')}")

    if not full_text:
        message = "No speech detected; file skipped."
        print(f"\n[WARN] {message}")
        result.warnings.append(message)
        print("=" * 50)
        return result

    print(f"\nTranscript:\n{full_text}")

    if mode == "single":
        print("\nTarget words:\n" + (targets[0] if targets else "(whole recording)"))
        print("\nProcessing...")
        output_dir.mkdir(parents=True, exist_ok=True)
        base = targets[0] if targets else clean_word(full_text)
        filename, collision = unique_filename(output_dir, base, set())
        if collision:
            message = f"Existing clip found; writing {filename} instead."
            print(f"\n[WARN] {message}")
            result.warnings.append(message)
        output_path = output_dir / filename
        try:
            run_ffmpeg(source, output_path)
        except (subprocess.CalledProcessError, OSError) as error:
            message = f"Could not export {source.name}: {error}"
            print(f"\n[WARN] {message}")
            result.warnings.append(message)
            print("=" * 50)
            return result
        word = targets[0] if targets else normalize_token(full_text)
        relative_audio = output_path.relative_to(output_audio_root).as_posix()
        result.entries.append(make_entry(
            next_id, word, detected_language, grade_level, relative_audio,
            full_text, speaker_id,
        ))
        result.exported_count = 1
        result.detected_count = 1
        print(f"\n[OK] {filename}")
        _print_summary(result)
        result.next_id = next_id + 1
        return result

    words: list[tuple[str, str, float, float]] = []
    for segment in segments:
        for item in (segment.words or []):
            token = clean_word(item.word)
            if not token or item.start is None or item.end is None:
                continue
            words.append((item.word.strip(), token, float(item.start), float(item.end)))

    result.detected_count = len(words)
    if targets:
        print("\nTarget words:")
        for target in targets:
            print(target)
    else:
        print("\nTarget words:\n(all recognized words)")

    print("\nProcessing...")
    matched_targets: set[str] = set()
    reserved: set[str] = set()
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, (raw_token, token, _start, _end) in enumerate(words):
        normalized = normalize_token(token)
        if targets and normalized not in targets:
            continue
        if targets:
            matched_targets.add(normalized)
        start, end = _clip_bounds(index, words, padding)
        filename, collision = unique_filename(output_dir, token, reserved)
        if collision:
            result.warnings.append(f"Existing clip found; writing {filename} instead.")
        output_path = output_dir / filename
        try:
            run_ffmpeg(source, output_path, start=start, duration=end - start)
        except (subprocess.CalledProcessError, OSError) as error:
            result.warnings.append(f"Could not export {token!r}: {error}")
            print(f"\n[WARN] Could not export {token!r}; skipped.")
            continue

        relative_audio = output_path.relative_to(output_audio_root).as_posix()
        result.entries.append(make_entry(
            next_id, normalized, detected_language, grade_level, relative_audio,
            raw_token, speaker_id, start, end,
        ))
        next_id += 1
        result.exported_count += 1
        if targets:
            print(f"[OK] {filename}")

    if targets:
        result.missing_targets = [target for target in targets if target not in matched_targets]
        if result.missing_targets:
            missing = ", ".join(result.missing_targets)
            result.warnings.append(f"Target word(s) not found: {missing}")
            print(f"\n[WARN] Target word(s) not found: {missing}")
    for warning in result.warnings:
        if warning.startswith("Existing clip"):
            print(f"\n[WARN] {warning}")

    if not result.entries and not words:
        result.warnings.append("No word timestamps returned.")
        print("\n[WARN] No word timestamps returned; file skipped.")
    elif not result.entries and targets:
        print("\n[WARN] No requested target words were exported.")

    _print_summary(result)
    result.next_id = next_id
    return result


def _print_summary(result: ProcessResult) -> None:
    skipped = max(0, result.detected_count - result.exported_count)
    print("\n" + "=" * 50)
    print("Processing Summary")
    print("=" * 50)
    print(f"Words detected: {result.detected_count}")
    print(f"Words exported: {result.exported_count}")
    print(f"Words skipped: {skipped}")
    print(f"Metadata entries added: {len(result.entries)}")
    if result.output_dir is not None:
        print(f"\nOutput:\n{result.output_dir}")
    if result.metadata_path is not None:
        print(f"\nMetadata:\n{result.metadata_path}")
    print("=" * 50)


def resolve_language(source: Path, override: str | None) -> tuple[str | None, bool]:
    normalized = normalize_language(override)
    if normalized:
        return normalized, False
    inferred = infer_language(source)
    return inferred, inferred is not None


def resolve_speaker(source: Path, override: str | None) -> tuple[str, bool]:
    if override:
        return override, False
    inferred = infer_speaker(source)
    if inferred:
        return inferred, True
    return "speaker_001", False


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
    parser.add_argument("--speaker-id", default=None,
                        help="Speaker ID override; inferred from the speaker folder by default")
    parser.add_argument("--word", action="append", default=None,
                        help="Target word to extract; repeat for multiple words")
    parser.add_argument("--padding", type=float, default=0.08,
                        help="Seconds added before/after each word in continuous mode")
    args = parser.parse_args()

    input_path = Path(args.input)
    files = find_audio_files(input_path)
    if not files:
        raise SystemExit(f"No supported audio files found at: {input_path}")

    existing_entries = load_all_entries(DEFAULT_METADATA_ROOT)
    next_id = next_dataset_id(existing_entries)
    datasets: dict[str, list[dict[str, Any]]] = {}
    dirty: set[str] = set()
    added = 0

    print(f"Loading Whisper model '{args.model}' on CPU (int8)...")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    setattr(model, "model_size_or_path", args.model)

    for source in files:
        language, inferred_language = resolve_language(source, args.language)
        if language is None and not inferred_language:
            print("[WARN] Language directory not found; using automatic detection.")
        speaker_id, inferred_speaker = resolve_speaker(source, args.speaker_id)
        if not inferred_speaker and not args.speaker_id:
            print("[WARN] Speaker directory not found; using speaker_001.")
        try:
            result = process_file(
                source=source,
                mode=args.mode,
                model=model,
                output_audio_root=DEFAULT_OUTPUT_AUDIO_ROOT,
                metadata_root=DEFAULT_METADATA_ROOT,
                next_id=next_id,
                language=language,
                grade_level=args.grade_level,
                speaker_id=speaker_id,
                target_words=args.word,
                padding=max(0.0, args.padding),
            )
        except Exception as error:  # Keep processing other files, but never hide the failure.
            print(f"[WARN] Could not process {source.name}: {error}")
            continue
        next_id = result.next_id
        if result.entries:
            folder = result.language_folder
            if folder not in datasets:
                datasets[folder] = load_dataset(metadata_path(DEFAULT_METADATA_ROOT, folder))
            datasets[folder].extend(result.entries)
            added += len(result.entries)
            dirty.add(folder)

    for folder in sorted(dirty):
        write_dataset(metadata_path(DEFAULT_METADATA_ROOT, folder), datasets[folder])

    print(f"\nDone. Added {added} entries across {len(dirty)} metadata file(s).")
    for folder in sorted(dirty):
        print(f"Metadata: {metadata_path(DEFAULT_METADATA_ROOT, folder)}")


if __name__ == "__main__":
    main()
