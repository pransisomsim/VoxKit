# Speech Dataset Generator (V1)

Local speech-to-dataset starter for English and Filipino recordings.

## Requirements

- Python 3.10+
- FFmpeg installed and available on PATH
- Internet for the first Whisper model download

## Setup (Linux Mint)

```bash
sudo apt update
sudo apt install ffmpeg python3-venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Input structure

Organize recordings by language and speaker. The language and speaker are inferred
from the directory names:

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

- `english` maps to Whisper language code `en`.
- `tagalog` (or `filipino`) maps to `tl`.
- The first directory below the language directory is used as the speaker ID.
- Supported formats: WAV, MP3, M4A, FLAC, OGG, AAC, WMA.
- A directory input is scanned recursively. A single audio file can also be
  passed directly; language and speaker then fall back to CLI options/defaults.

Language is never inferred from an arbitrary filename.

## Modes

One recording contains one target word:

```bash
python src/main.py --mode single --input input/audio/english/speaker_001/recording_001.wav \
  --word dog
```

A recording contains a sentence or passage. Without `--word`, export one clip per
recognized word:

```bash
python src/main.py --mode continuous \
  --input input/audio/english/speaker_001/recording_001.wav --model small
```

`--model small` is recommended for child speech. The CLI default is `tiny` for
speed; see [Accuracy guide](#accuracy-guide-especially-child-voices).

Extract only selected words (repeat `--word` for several targets):

```bash
python src/main.py --mode continuous \
  --input input/audio/english/speaker_001/recording_001.wav \
  --word dog --word shed
```

Target matching is case-insensitive and ignores surrounding punctuation while
keeping apostrophes and hyphens. Every occurrence is exported. Missing targets
are reported in the console.

Scan a whole directory tree:

```bash
python src/main.py --mode continuous --input input/audio
```

Manual overrides remain available:

```bash
python src/main.py --mode continuous --language tl --model small \
  --grade-level Kindergarten --speaker-id speaker_001 --padding 0.08
```

`--language auto` (the default) uses the language directory when present,
otherwise lets Whisper detect the language per recording. When the language is
known, `--language en` or `--language tl` is safer than relying on detection.

## Accuracy guide (especially child voices)

Model size is the biggest factor. `tiny` is fast but often unusable for child
voices. On a real 3.3-second child recording named
`the_fish_is_in_the_pond.wav`, the same file produced different transcripts:

| Model | Transcript |
|---|---|
| `tiny` | `That's it, that's all for now.` |
| `base` | `The fish is on the boat.` / `The fish is on the corn.` |
| `small` | `The fish is on the pond.` |

Use:

```bash
python src/main.py --mode continuous \
  --input input/audio/english/speaker_001/the_fish_is_in_the_pond.wav \
  --model small --language en
```

Guidelines:

- Use `small` as the practical minimum for child speech. Use `medium` or a
  large model if CPU/RAM allows.
- Always set the language when you know it (`--language en`, `--language tl`).
- Record one speaker at a time, close to the microphone, in a quiet room.
- The filename is not ground truth. Verify what the audio actually says before
  trusting the transcript. Inspect duration/format with:
  ```bash
  ffprobe -v error -show_entries format=duration:stream=codec_name,sample_rate,channels \
    -of default=nw=1 input/audio/english/speaker_001/the_fish_is_in_the_pond.wav
  ```
- `--word` filters recognized tokens; it does not correct a wrong transcript. If
  Whisper hears "boat" instead of "pond", `--word pond` will report the target
  as missing.
- Automatic transcription is approximate. Review clips and metadata before using
  them as training ground truth.
- For a production child-speech dataset, the strongest remaining option is
  fine-tuning a Whisper model on reviewed child recordings.

## Output structure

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

- Each source recording gets its own folder named after the file stem.
- Clips are named from the recognized word, lowercased and sanitized.
- Repeated words become `the.wav`, `the_02.wav`, `the_03.wav`.
- Existing clips are never overwritten; a new suffix is used instead.
- Rerunning the same recording creates another full set of clips and metadata
  entries (`_02`, `_03`, ...). This is intentional to protect existing data, but
  it means reruns are not deduplicated automatically.
- English and Tagalog metadata are stored separately.
- `WR###` IDs are globally unique across all new metadata files. Allocation scans
  every `output/metadata/**/dataset.json`, including the legacy root dataset.

### Metadata format

```json
{
  "id": "WR001",
  "word": "dog",
  "language": "English",
  "grade_level": "Kindergarten",
  "audio_file": "english/speaker_001/recording_001/dog.wav",
  "transcription": "dog",
  "speaker_id": "speaker_001",
  "pronunciation": null,
  "start_time": 1.25,
  "end_time": 1.82
}
```

`audio_file` is relative to `output/audio/`. For example,
`output/audio/english/speaker_001/recording_001/dog.wav` is referenced as
`english/speaker_001/recording_001/dog.wav`.

`transcription` keeps the original recognized token. `word` is the normalized,
lowercase form. In continuous mode timestamps are approximate Whisper word
boundaries. `pronunciation` stays `null` until a separate scoring stage exists.

### Reruns and resetting development output

Do not rerun the same source expecting replacement clips. The tool appends new
suffixed clips and new metadata entries. To start from a clean development output,
first verify that you do not need the generated files, then remove only the
generated output directories:

```bash
rm -rf output/audio output/metadata
mkdir -p output/audio output/metadata
```

This is destructive. It does not touch `input/`. To preserve old data, use a
separate output copy or the legacy migration script before removing anything.

## Legacy data and migration

The old flat layout (`output/audio/*.wav`, `output/metadata/dataset.json`) is
never deleted or overwritten automatically. Existing IDs are included when
allocating new IDs.

To copy legacy clips into the new layout without touching the old files, run:

```bash
python scripts/migrate_legacy.py --dry-run   # preview
python scripts/migrate_legacy.py             # copy + write per-language metadata
```

Migrated clips go under `output/audio/<language>/<speaker>/legacy/`. Entries whose
source audio cannot be found stay only in the legacy dataset and are reported.

## Tests

Tests use temporary directories and mocked transcription/audio export. They do
not download Whisper models or require FFmpeg:

```bash
python -m unittest discover -s tests -t . -v
```

## Important limitations

- Whisper's language detection is per recording, not reliable word-by-word
  language identification. Code-switching within one recording may be mislabeled.
- `tiny` is much less accurate than `small` or larger, especially for child
  voices.
- Automatic transcription can make mistakes. Filenames are not evidence of the
  spoken content. Review transcripts and clips before using them as ground-truth
  training data.
- Word timestamps are approximate, not exact word boundaries.
- Padding is added around each word to avoid cutting phonemes. Padding is reduced
  when adjacent words are close so clips do not unnecessarily include neighbors.
- In `single` mode, the entire recording is one sample. Use it only when the
  recording is intended to contain one target word.
- Speaker IDs come from directory names or `--speaker-id`; this tool does not do
  speaker diarization.
- `pronunciation: null` does not mean the pronunciation is correct or incorrect.
