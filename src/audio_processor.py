from __future__ import annotations

import re
import subprocess
from pathlib import Path

INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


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


def sanitize_filename(text: str) -> str:
    cleaned = clean_word(text)
    cleaned = INVALID_FILENAME_CHARS.sub("", cleaned)
    cleaned = re.sub(r"[^\w\s'-]", "", cleaned, flags=re.UNICODE)
    cleaned = re.sub(r"\s+", "_", cleaned).strip(" ._-")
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


def generate_recording_filename(transcript: str, directory: Path,
                                reserved: set[str] | None = None) -> str:
    """Build a sanitized, non-colliding WAV filename from a transcript."""
    reserved = reserved if reserved is not None else set()
    return unique_filename(directory, transcript or "recording", reserved)[0]


def trim_audio(source: Path, output: Path, start: float, end: float) -> None:
    """Export a trimmed mono 16 kHz PCM WAV between two timestamps."""
    if end <= start:
        raise ValueError("Trim end must be greater than start.")
    run_ffmpeg(source, output, start=max(0.0, start), duration=end - start)
