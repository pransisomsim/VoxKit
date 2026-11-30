from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.main import (  # noqa: E402
    DEFAULT_METADATA_ROOT,
    DEFAULT_OUTPUT_AUDIO_ROOT,
    language_folder,
    language_name,
    load_dataset,
    metadata_path,
    normalize_language,
    safe_component,
    sanitize_filename,
    unique_filename,
    write_dataset,
)


def migrate_legacy(
    audio_root: Path = DEFAULT_OUTPUT_AUDIO_ROOT,
    metadata_root: Path = DEFAULT_METADATA_ROOT,
    recording_folder: str = "legacy",
    dry_run: bool = False,
) -> None:
    legacy_path = metadata_root / "dataset.json"
    if not legacy_path.exists():
        print(f"No legacy dataset found at {legacy_path}; nothing to migrate.")
        return

    legacy_entries = load_dataset(legacy_path)
    migrated_by_folder: dict[str, list[dict[str, Any]]] = {}
    skipped_missing: list[str] = []

    for entry in legacy_entries:
        code = normalize_language(str(entry.get("language") or ""))
        folder = language_folder(code)
        speaker = safe_component(str(entry.get("speaker_id") or "speaker_001"))
        old_audio = str(entry.get("audio_file") or "")
        source = audio_root / old_audio
        if not old_audio or not source.exists():
            skipped_missing.append(f"{entry.get('id')} ({old_audio or 'no audio_file'})")
            continue

        if folder not in migrated_by_folder:
            migrated_by_folder[folder] = load_dataset(metadata_path(metadata_root, folder))
        target_entries = migrated_by_folder[folder]
        existing_ids = {str(item.get("id")) for item in target_entries}
        if str(entry.get("id")) in existing_ids:
            continue

        destination_dir = audio_root / folder / speaker / sanitize_filename(recording_folder)
        destination_dir.mkdir(parents=True, exist_ok=True)
        filename, _ = unique_filename(destination_dir, source.stem, set())
        destination = destination_dir / filename
        relative_audio = destination.relative_to(audio_root).as_posix()

        if dry_run:
            print(f"[DRY RUN] {source} -> {destination}")
        else:
            shutil.copy2(source, destination)
            print(f"[OK] {source} -> {destination}")

        migrated = dict(entry)
        migrated["language"] = language_name(code)
        migrated["speaker_id"] = speaker
        migrated["audio_file"] = relative_audio
        target_entries.append(migrated)

    if dry_run:
        print(f"Dry run: {sum(len(items) for items in migrated_by_folder.values())} "
              f"entries would be migrated.")
    else:
        for folder, entries in migrated_by_folder.items():
            write_dataset(metadata_path(metadata_root, folder), entries)
            print(f"Metadata updated: {metadata_path(metadata_root, folder)}")
    if skipped_missing:
        print("Entries left in the legacy dataset because their audio was missing:")
        for item in skipped_missing:
            print(f"  - {item}")
    print(f"Legacy dataset preserved at {legacy_path}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy legacy flat dataset output into the language/speaker layout."
    )
    parser.add_argument("--audio-root", type=Path, default=DEFAULT_OUTPUT_AUDIO_ROOT)
    parser.add_argument("--metadata-root", type=Path, default=DEFAULT_METADATA_ROOT)
    parser.add_argument("--recording-folder", default="legacy",
                        help="Recording folder used for migrated clips")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    migrate_legacy(
        audio_root=args.audio_root,
        metadata_root=args.metadata_root,
        recording_folder=args.recording_folder,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
