from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

try:
    from .audio_processor import (
        clean_word,
        generate_recording_filename,
        normalize_token,
        run_ffmpeg,
        safe_component,
        sanitize_filename,
        trim_audio,
        unique_filename,
    )
    from . import recorder, transcriber
except ImportError:  # pragma: no cover - when run as `python src/main.py`
    from audio_processor import (
        clean_word,
        generate_recording_filename,
        normalize_token,
        run_ffmpeg,
        safe_component,
        sanitize_filename,
        trim_audio,
        unique_filename,
    )
    import recorder
    import transcriber

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
DEFAULT_INPUT_AUDIO_ROOT = Path("input/audio")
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
    precomputed: tuple[list[Any], Any] | None = None,
) -> ProcessResult:
    targets = [normalize_token(word) for word in (target_words or []) if normalize_token(word)]
    segments, info = precomputed if precomputed is not None else transcribe(model, source, language)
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


def _ask(prompt: str) -> str:
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        print()
        return ""


def _parse_word_selection(raw: str, total: int) -> list[int]:
    indices: list[int] = []
    for part in raw.replace(" ", ",").split(","):
        if not part:
            continue
        if "-" in part:
            start_text, _, end_text = part.partition("-")
            try:
                start, end = int(start_text), int(end_text)
            except ValueError:
                continue
            candidates = range(min(start, end), max(start, end) + 1)
        else:
            try:
                candidates = [int(part)]
            except ValueError:
                continue
        for index in candidates:
            if 1 <= index <= total and index not in indices:
                indices.append(index)
    return indices


def select_words_interactively(
    words: list[tuple[str, str, float, float]],
) -> list[str] | None:
    """Let the user pick which recognized words to extract; blank means all."""
    if not words:
        print("\nNo word timestamps detected; the whole recording will be used.")
        return None
    print("\nDetected words:")
    for index, (_raw, token, start, end) in enumerate(words, 1):
        print(f"  [{index:>2}] {token:<16} {start:6.2f}s - {end:6.2f}s")
    raw = _ask("\nWords to extract (e.g. 1,3-5; blank = all): ").strip()
    if not raw:
        return None
    selected = [words[index - 1][1] for index in _parse_word_selection(raw, len(words))]
    if not selected:
        print("[WARN] No valid selection; extracting all words.")
        return None
    return selected


def _microphone_label(devices: list[Any], device: int | None) -> str:
    if device is None:
        try:
            return f"{recorder.default_input_name()} (default)"
        except recorder.RecorderError:
            return "Default Input Device"
    for item in devices:
        if item.index == device:
            return item.name
    return f"Device {device}"


def _print_recorder_banner(devices: list[Any], device: int | None, sample_rate: int) -> None:
    print("=" * 50)
    print("Speech Dataset Generator - Recorder")
    print("=" * 50)
    print()
    print(f"Microphone: {_microphone_label(devices, device)}")
    print(f"Sample Rate: {sample_rate} Hz")
    print("Channels: Mono")
    if len(devices) > 1:
        print("\nAvailable input devices:")
        for item in devices:
            marker = "*" if item.is_default else " "
            print(f" {marker} [{item.index}] {item.name}")


def _save_recording(
    temp_path: Path,
    edited_text: str,
    code: str | None,
    speaker_id: str,
    args: argparse.Namespace,
    model: WhisperModel,
    transcript: Any,
    next_id: int,
) -> tuple[Path, ProcessResult | None]:
    folder = language_folder(code)
    destination_dir = DEFAULT_INPUT_AUDIO_ROOT / folder / speaker_id
    destination_dir.mkdir(parents=True, exist_ok=True)
    filename = generate_recording_filename(edited_text, destination_dir)
    destination = destination_dir / filename
    shutil.move(str(temp_path), str(destination))
    print(f"\n[OK] Saved recording: {destination}")

    target_words = select_words_interactively(transcript.words)
    try:
        result = process_file(
            source=destination,
            mode="continuous",
            model=model,
            output_audio_root=DEFAULT_OUTPUT_AUDIO_ROOT,
            metadata_root=DEFAULT_METADATA_ROOT,
            next_id=next_id,
            language=code,
            grade_level=args.grade_level,
            speaker_id=speaker_id,
            target_words=target_words,
            padding=max(0.0, args.padding),
            precomputed=(transcript.segments, transcript.info),
        )
    except Exception as error:
        print(f"[WARN] Could not process {destination.name}: {error}")
        return destination, None
    return destination, result


def run_record_mode(args: argparse.Namespace) -> None:
    """Interactive record -> transcribe -> review -> dataset workflow."""
    try:
        devices = recorder.list_input_devices()
    except recorder.RecorderError as error:
        raise SystemExit(f"Microphone unavailable: {error}") from error

    if args.device is not None and not any(item.index == args.device for item in devices):
        raise SystemExit(f"Input device {args.device} was not found.")
    if not devices and args.device is None:
        raise SystemExit("No microphone input devices were found.")

    _print_recorder_banner(devices, args.device, args.sample_rate)

    print(f"\nLoading Whisper model '{args.model}' on CPU (int8)...")
    model = transcriber.load_model(args.model)

    existing_entries = load_all_entries(DEFAULT_METADATA_ROOT)
    next_id = next_dataset_id(existing_entries)
    datasets: dict[str, list[dict[str, Any]]] = {}
    dirty: set[str] = set()
    added = 0
    forced_language = normalize_language(args.language)

    while True:
        workdir = Path(tempfile.mkdtemp(prefix="sds_record_"))
        temp_path = workdir / "recording.wav"
        try:
            try:
                duration = recorder.record_until_stop(
                    temp_path,
                    samplerate=args.sample_rate,
                    channels=1,
                    device=args.device,
                )
            except KeyboardInterrupt:
                print("\nRecording cancelled.")
                break
            except recorder.RecorderError as error:
                print(f"\n[ERROR] {error}")
                break

            if duration <= 0:
                print("[WARN] No audio was captured; stopping.")
                break

            try:
                transcript = transcriber.transcribe_audio(model, temp_path, forced_language)
            except Exception as error:
                print(f"[WARN] Transcription failed: {error}")
                break

            chosen_language = forced_language or transcript.detected_language
            edited_text = transcript.text
            action = ""

            while True:
                print("\n" + "=" * 50)
                print("Recording Complete")
                print("=" * 50)
                print(f"\nDuration: {int(duration) // 60:02d}:{int(duration) % 60:02d}")
                print(f"Detected Language: {language_name(chosen_language)}")
                print(f"\nTranscription:\n\"{edited_text or '(no speech detected)'}\"")
                print("\nWhat would you like to do?")
                print("\n[1] Save recording")
                print("[2] Record again")
                print("[3] Discard recording")
                print("[4] Edit transcription manually")
                print("[5] Change language")
                print("[6] Trim recording")
                print("[7] Quit recorder")
                choice = _ask("\nChoose [1-7]: ").strip()

                if choice in ("7", "q", "quit"):
                    action = "quit"
                    break
                if choice == "1":
                    action = "save"
                    break
                if choice == "2":
                    action = "again"
                    break
                if choice == "3":
                    action = "discard"
                    break
                if choice == "4":
                    new_text = _ask("New transcription: ").strip()
                    if new_text:
                        edited_text = new_text
                    continue
                if choice == "5":
                    code = _ask("Language [en/tl/auto]: ").strip().lower()
                    if code in ("en", "tl"):
                        chosen_language = code
                    elif code in ("auto", ""):
                        chosen_language = transcript.detected_language
                    else:
                        print("[WARN] Unsupported language; use en, tl, or auto.")
                        continue
                    try:
                        transcript = transcriber.transcribe_audio(model, temp_path, chosen_language)
                        edited_text = transcript.text
                    except Exception as error:
                        print(f"[WARN] Re-transcription failed: {error}")
                    continue
                if choice == "6":
                    try:
                        start = float(_ask("Trim start (seconds): ").strip() or "0")
                        end = float(_ask("Trim end (seconds): ").strip() or str(duration))
                        trimmed = workdir / "trimmed.wav"
                        trim_audio(temp_path, trimmed, start, end)
                        temp_path.unlink(missing_ok=True)
                        trimmed.replace(temp_path)
                        duration = max(0.0, end - start)
                        transcript = transcriber.transcribe_audio(model, temp_path, chosen_language)
                        edited_text = transcript.text
                    except (ValueError, OSError, subprocess.CalledProcessError) as error:
                        print(f"[WARN] Trim failed: {error}")
                    continue
                print("[WARN] Enter a number from 1 to 7.")

            if action == "quit":
                break
            if action == "again":
                continue
            if action == "discard":
                print("[OK] Recording discarded.")
            elif not edited_text:
                print("[WARN] Cannot save a recording without a transcript. "
                      "Edit the transcription or record again.")
            else:
                code = chosen_language or transcript.detected_language
                speaker_id = safe_component(args.speaker_id or "speaker_001")
                _destination, result = _save_recording(
                    temp_path=temp_path,
                    edited_text=edited_text,
                    code=code,
                    speaker_id=speaker_id,
                    args=args,
                    model=model,
                    transcript=transcript,
                    next_id=next_id,
                )
                if result is not None:
                    next_id = result.next_id
                    if result.entries:
                        result_folder = result.language_folder
                        if result_folder not in datasets:
                            datasets[result_folder] = load_dataset(
                                metadata_path(DEFAULT_METADATA_ROOT, result_folder)
                            )
                        datasets[result_folder].extend(result.entries)
                        dirty.add(result_folder)
                        added += len(result.entries)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

        again = _ask("\nRecord another? [y/N]: ").strip().lower()
        if again not in ("y", "yes"):
            break

    for folder in sorted(dirty):
        write_dataset(metadata_path(DEFAULT_METADATA_ROOT, folder), datasets[folder])

    print(f"\nDone. Added {added} entries across {len(dirty)} metadata file(s).")
    for folder in sorted(dirty):
        print(f"Metadata: {metadata_path(DEFAULT_METADATA_ROOT, folder)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe recordings and create word-level speech datasets."
    )
    parser.add_argument("--mode", choices=["single", "continuous", "record"], required=True,
                        help="single: one recording is one target; continuous: split into words; "
                             "record: interactive microphone recording")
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
    parser.add_argument("--device", type=int, default=None,
                        help="Input device index for --mode record (default: system default)")
    parser.add_argument("--sample-rate", type=int, default=16000,
                        help="Recording sample rate for --mode record (default: 16000)")
    args = parser.parse_args()

    if args.mode == "record":
        run_record_mode(args)
        return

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
