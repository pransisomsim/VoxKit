# Task: Upgrade Speech Dataset Generator — Input/Output Organization and Target-Word Extraction

You are working on my existing Python project, `speech-dataset-generator`.

Your task is to upgrade the existing implementation while preserving its current functionality. Do not rewrite the entire project unnecessarily.

## 1. First, inspect the existing project

Before making changes:

- Read `src/main.py`.
- Inspect the current project structure.
- Read `requirements.txt` and `README.md`.
- Understand the existing transcription, audio extraction, and metadata generation workflow.
- Identify potential compatibility issues before modifying anything.

Do not assume the implementation works differently from what the source code actually shows.

## 2. New input directory structure

Organize input recordings by language and speaker.

Required structure:

```text
input/
└── audio/
    ├── english/
    │   ├── speaker_001/
    │   │   ├── recording_001.wav
    │   │   └── recording_002.wav
    │   └── speaker_002/
    │       └── recording_001.wav
    │
    └── tagalog/
        ├── speaker_001/
        │   ├── recording_001.wav
        │   └── recording_002.wav
        └── speaker_002/
            └── recording_001.wav
```

Requirements:

- Support WAV, MP3, M4A, FLAC, OGG, AAC, and WMA.
- Automatically determine the language from the parent language directory.
- Map `english` to Whisper language code `en`.
- Map `tagalog` to Whisper language code `tl`.
- Automatically determine the speaker ID from the speaker directory.
- Retain manual CLI overrides for language and speaker ID.
- Continue supporting a directly supplied audio file.
- Support scanning nested directories when a directory is supplied.

If the language or speaker cannot be inferred, use the existing CLI defaults or explicitly supplied options.

Do not infer a language from an arbitrary filename.

## 3. New output directory structure

Separate audio output and metadata by language, speaker, and source recording.

Required structure:

```text
output/
├── audio/
│   ├── english/
│   │   └── speaker_001/
│   │       └── recording_001/
│   │           ├── the.wav
│   │           ├── dog.wav
│   │           └── shed.wav
│   │
│   └── tagalog/
│       └── speaker_001/
│           └── recording_001/
│               ├── ang.wav
│               ├── aso.wav
│               └── bahay.wav
│
└── metadata/
    ├── english/
    │   └── dataset.json
    └── tagalog/
        └── dataset.json
```

Requirements:

- Use the source recording's filename without its extension as the recording folder.
- Avoid mixing clips from different recordings.
- Separate English and Tagalog metadata.
- Preserve globally unique `WR###` IDs across both metadata files. Implement a reliable ID allocation strategy that checks existing metadata before assigning IDs.
- Do not overwrite existing audio clips.
- Create output directories automatically.

## 4. Target-word extraction

Upgrade continuous mode to support target-word filtering.

Examples:

Extract every recognized word:

```bash
python src/main.py --mode continuous \
  --input input/audio/english/speaker_001/recording_001.wav
```

Extract only `shed`:

```bash
python src/main.py --mode continuous \
  --input input/audio/english/speaker_001/recording_001.wav \
  --word shed
```

Extract multiple target words:

```bash
python src/main.py --mode continuous \
  --input input/audio/english/speaker_001/recording_001.wav \
  --word dog --word shed
```

Requirements:

- Change `--word` to support multiple values, preferably using `action="append"`.
- Compare target words against recognized tokens case-insensitively.
- Normalize surrounding punctuation before comparison.
- Preserve apostrophes and hyphens where appropriate.
- Extract every occurrence of a requested word.
- If a target word is not found, report it clearly.
- Do not silently substitute another recognized word.
- When no target words are supplied, preserve the existing behavior of extracting all recognized words.

## 5. Filename generation

Replace the current source-based naming convention:

```text
the_dog_is_on_top_of_the_shed_0003_001.wav
the_dog_is_on_top_of_the_shed_0004_002.wav
```

Use the recognized word instead:

```text
dog.wav
is.wav
shed.wav
```

If a word appears more than once in the same recording:

```text
the.wav
the_02.wav
the_03.wav
```

Requirements:

- Generate filenames from the recognized word.
- Remove surrounding punctuation.
- Convert filenames to lowercase.
- Sanitize characters that are invalid in filenames.
- Prevent overwriting existing files.
- Resolve filename collisions safely.
- Ensure the filename and metadata `audio_file` value always match.

Do not use the entire recording transcription as the filename.

## 6. Metadata requirements

Preserve the existing schema:

```json
{
  "id": "WR001",
  "word": "dog",
  "language": "English",
  "grade_level": "Kindergarten",
  "audio_file": "dog.wav",
  "transcription": "dog",
  "speaker_id": "speaker_001",
  "pronunciation": null,
  "start_time": 1.25,
  "end_time": 1.82
}
```

Requirements:

- Preserve the existing fields.
- Keep timestamps for continuous-mode extraction.
- Preserve the original recognized token in `transcription`.
- Use the normalized target word in `word`.
- Use the correct language name (`English` or `Filipino`) in metadata.
- Ensure `audio_file` points to the generated clip. Since audio is organized into subdirectories, use a consistent relative path and document it.
- Do not automatically mark pronunciation as correct based only on Whisper transcription.

## 7. Improve processing and console output

Make the terminal output readable.

Instead of dumping long lists of generated filenames, show a summary such as:

```text
==================================================
Speech Dataset Generator
==================================================

Language: English
Speaker: speaker_001
Source: recording_001.wav
Mode: continuous
Model: tiny

Transcript:
The dog is on top of the shed.

Target words:
shed

Processing...

[OK] shed.wav

==================================================
Processing Summary
==================================================
Words detected: 7
Words exported: 1
Words skipped: 6
Metadata entries added: 1

Output:
output/audio/english/speaker_001/recording_001/

Metadata:
output/metadata/english/dataset.json
==================================================
```

For full extraction, show the number of detected and exported words without printing an excessively long filename list.

Provide clear warnings for:

- No speech detected.
- Requested target words not found.
- Audio export failures.
- Missing language or speaker directory.
- Existing output files.
- Invalid audio files.

## 8. Preserve existing functionality

Do not remove:

- Faster-Whisper transcription.
- CPU `int8` model loading.
- FFmpeg conversion to mono 16 kHz PCM WAV.
- `single` and `continuous` modes.
- Grade-level option.
- Speaker ID option.
- Language override.
- Padding option.
- Existing metadata fields.
- Unique dataset IDs.

Keep the implementation modular and readable.

Avoid unnecessary dependencies.

## 9. Important audio extraction considerations

The existing implementation uses padding around word timestamps.

Review the current padding behavior and ensure adjacent clips do not unnecessarily contain large portions of neighboring words.

Do not blindly remove padding because it may cut off phonemes.

Keep padding configurable.

Do not claim that Whisper timestamps are perfectly accurate. They are approximate word boundaries.

## 10. Backward compatibility and migration

The current project already contains:

```text
output/audio/
output/metadata/dataset.json
```

There may be existing metadata entries and audio clips.

Requirements:

- Do not delete existing data.
- Do not automatically overwrite or discard the old dataset.
- If old metadata needs migration, implement an explicit migration command or provide a separate migration script.
- Document how existing data is handled.
- Ensure new records are not accidentally assigned duplicate IDs.

## 11. Testing

Implement or update tests for:

1. Language detection from `english/` and `tagalog/` folders.
2. Speaker ID detection from speaker folders.
3. Nested directory scanning.
4. Single-word extraction.
5. Multiple target-word extraction.
6. Case-insensitive target matching.
7. Repeated word occurrences.
8. Filename sanitization.
9. Filename collision prevention.
10. Separate language metadata.
11. Globally unique metadata IDs.
12. No-target behavior (extract all words).
13. Missing target-word handling.
14. Existing dataset preservation.

Use temporary directories and mocked transcription/audio-export functions where appropriate. Do not require downloading Whisper models to run unit tests.

## 12. Documentation

Update README.md with:

- New input/output directory structure.
- Installation instructions.
- CLI usage examples.
- Language and speaker inference rules.
- Target-word extraction examples.
- Metadata format and relative audio path convention.
- Existing dataset migration instructions.
- Known limitations of Whisper word timestamps.

## 13. Implementation rules

- Modify the existing project, not an unrelated replacement.
- Do not introduce unnecessary abstractions or dependencies.
- Keep functions small and responsibilities clear.
- Use Python type hints.
- Handle file and subprocess errors properly.
- Do not silently discard metadata.
- Do not modify or read `.env` files.
- Do not delete existing audio or metadata.
- Do not claim tests passed unless they were actually executed.

## 14. Final report

After implementation, provide:

1. Summary of changes.
2. Files created or modified.
3. New CLI examples.
4. Test results and commands executed.
5. Any remaining limitations.
6. Migration steps, if required.

Work incrementally. Inspect first, implement, run tests, review the final diff, and then report the result.

Do not stop after merely proposing a plan. Complete the implementation.
