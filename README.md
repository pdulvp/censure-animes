# censure-animes — détection des splices non doublés (censure)

Repère les segments où la piste de doublage français d’un épisode de dessin animé n'a pas été doublé 
afin de pouvoir lire une version censurée et purement française, via des listes de lectures (playlist VLC/XPSF)

La détection repose exclusivement sur une **corrélation croisée audio** entre
les deux pistes audio du fichier . Whisper sert ensuite à *confirmer* qu’une
région candidate correspond bien à de la parole japonaise (et non à de la
musique commune ou à la piste française).

Les DVD contenant les deux pistes audio, il faut en faire des vidéos avec les deux pistes audio fr et jp.

## Example sur Dragon Ball

Example de détection des zones non traduites en Français. Ces passages seront coupés dans la playlist XPSF de l'épisode via https://github.com/pdulvp/credits-appender.

01x03 - Le nuage supersonique de Tortue Géniale

  ░░░░░▓░░░░░░░░░░░░░░░░░░░░▓▓░░▓▓▓▓░░░░░░  

01x05 - Yamcha l'enfant terrible du désert

  ░░▓░░░░░░░░░░░░░░░░▓▓░░░░░░░░░░░░░░░░░░░  

01x09 - Les carottes sont cuites

  ░░░░▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  
  
01x17 - Entrainement intensif

  ░░▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  

## Status

Fonctionne au moins sur : 

| | Dessin animé (à partir de DVD `non censuré`)  |
|---|---|
| `OK` | Dragon Ball |
| `OK` | Nicky Larson |
| `OK` | Ranma 1/2 |

## Files

| Path | Purpose |
|---|---|
| `detect_cuts.py` | the detection pipeline; writes JSON files `<video>.cuts.json` next to the video |
| `pylibs/` | bundled Python deps (numpy, faster-whisper, …) — no pip install needed |
| `models/` | bundled faster-whisper model (int8), configured in `whisper-model.json` |

`credits-edit.sh` consumes the JSON's `kept` list
when generating XSPFs for a series: every kept segment becomes its own movie
track in the playlist.

## Requirements

- `ffmpeg` + `ffprobe` in `PATH`
- `python3` (3.13 tested) with `numpy` — both are available via the bundled
  `pylibs/`, which `detect_cuts.py` adds to `sys.path` automatically
- `faster-whisper` + the configured Whisper model — bundled in `pylibs/` /
  `models/`, auto-detected. If missing, the script still runs and marks regions
  `unverified` instead of confirming them
- videos with **2 audio streams** (French dub + Japanese original, any order)

## Debian package

Build the versioned package with:

```bash
prel build
# or: prel run deb
# release build: prel build --release
```

This creates `build/censure-animes_<version>_amd64.deb`. The package installs
everything under `/opt/censure-animes/`; it does not install Python libraries
or model files elsewhere on the system.

```bash
sudo apt install ./build/censure-animes_0.7.0_amd64.deb
/opt/censure-animes/detect_cuts.py "/path/to/video.mkv"
```

Python 3.13 and `ffmpeg`/`ffprobe` remain system requirements because the
bundled native Python modules target CPython 3.13 on x86-64 Linux.

## Updating bundled Python libraries

`requirements.txt` is the dependency manifest, like npm's `package.json`.
Edit its version ranges, then rebuild `pylibs/` without touching the system
Python installation:

```bash
prel run update-libs
prel build
```

The updater uses only prebuilt wheels and installs into a temporary folder
before replacing `pylibs/`. Additional arguments are appended to `pip install`.

## Updating the Whisper model

`whisper-model.json` records the model repo, requested revision, and resolved
snapshot used by the script and the deb. Refresh the current model with:

```bash
prel run update-model
```

To select another faster-whisper model or revision:

```bash
prel run update-model --repo Systran/faster-whisper-small --revision main
prel build
```

The downloader writes only to `models/` and updates `whisper-model.json` after
a successful download. Commit the JSON change separately when you want to
record the new model selection.

## Usage

```bash
cd /mnt/Data/Works/censure-animes

# single video
python3 detect_cuts.py "/mnt/Dragon Ball/03 - Le nuage supersonique de Tortue Géniale"

# a whole folder: every video, recursively, in path order
python3 detect_cuts.py "/mnt/Dragon Ball"
#   - videos that already have a <video>.cuts.json beside them are SKIPPED
#     (resume-friendly: safe to interrupt and re-run)
#   - --force reprocesses them (use after a pipeline change to refresh JSONs)
#   - a bad file prints ERROR and the run continues with the next video;
#     a FAILED list is printed at the end, exit code 1 if anything failed
#   - whisper is loaded once for the whole folder

```

### Options (`detect_cuts.py`)

| Option | Default | Meaning |
|---|---|---|
| `video` | — | a video file, or a folder (all videos in it, recursively) |
| `--target` | `0` | stream to inspect (the dub) |
| `--ref` | `1` | reference stream (the original) |
| `--margin` | `0.5` | seconds of headroom added around each cut |
| `--out FILE` | `<video>.cuts.json` | JSON output path (single video only) |
| `--coarse-th` | `0.20` | correlation threshold of the 8 s coarse pass |
| `--fine-th` | `0.15` | correlation threshold of the 4 s fine scan (q fallback path) |
| `--ncc-th` | `0.55` | NCC threshold of the fine/refine/micro stages |
| `--no-whisper` | off | skip language/speech confirmation (regions come out `unverified`) |
| `--models-dir DIR` | `./models` | faster-whisper model cache |
| `--skip-review` | off | also cut `needs_review` regions (default: they stay in `kept`) |
| `--force` | off | folder mode: reprocess videos that already have a `.cuts.json` |

## How the detection works

### Principle

In a spliced region both streams carry the **same scene** (same performance,
different recording), so the normalized cross-correlation between the dub
track and the original rises well above the "different content" noise floor.
Elsewhere the dub and the original are different audio, and the correlation
stays low. A probe of the dub track is slid along the timeline and matched
against a ±30 s window of the original; the peak normalized correlation `q`
at each position is the local "same content?" score.

`q` is normalized by the norms of the full ±30 s reference window and the
probe, so for the same content **q scales roughly as √(probe length)**: a
splice scoring q ≈ 0.20 with an 8 s probe scores only ≈ 0.07–0.10 with a
1 s probe. Thresholds below are tuned per pass against that scaling.

The fine/refine/micro stages instead use **NCC** (proper normalized cross-
correlation): each candidate alignment is normalized by the energy of the
reference segment *at that lag*, not by the whole window, so the score is
the true correlation coefficient, independent of loudness (~0.9+ for the
same recording, ≤ ~0.5 for different content). Unlike `q`, NCC does not
collapse on quiet splice tails next to loud passages, and peak picking
cannot lock onto a loud but wrong alignment. NCC probes below RMS 0.02 are
skipped (near-silent noise otherwise scores spuriously high).

### Pipeline stages

1. **Extraction.** Both streams are extracted as 16 kHz mono WAV.

2. **Role check (whisper, 3 windows).** Whisper detects the language of
   each stream over three 30 s windows — 0 s, 2 min, 10 min — and votes
   weighted by detection probability. This matters because openings are
   often the original Japanese on **both** tracks, so the first window
   alone can mislead. If a:0 votes Japanese and a:1 French, the roles are
   swapped automatically; otherwise the assumption a:0=dub, a:1=original
   stands. (With `--no-whisper` the roles are simply assumed.)

3. **Coarse scan — three passes.** Probes are stepped every 2 s over the
   whole timeline (silent probes, RMS < 0.002, are skipped):

   | pass | probe | threshold | what it catches |
   |---|---|---|---|
   | coarse 1 | 8 s | q > 0.20 | strong, long splices (very selective) |
   | coarse 2 | 4 s | q > 0.15 | splices 4–8 s long, which the 8 s probe can never fully contain (a ~7 s splice peaks at q ≈ 0.14 on an 8 s probe) |
   | coarse 3 | 1 s | q > 0.10 | *fragmentary* splices: same scene but a different edit/version, where the audio timing only aligns in ~1 s fragments, so no longer probe ever reaches threshold (peaks around q 0.16) |

   The passes' hits are merged (gaps ≤ 6 s closed, regions < 3 s dropped).
   The passes overlap somewhat (a √(probe) rescaled single 1 s pass would
   catch most of the same); the redundancy costs time, not accuracy, and
   each pass still has a niche the others can miss at these thresholds.

4. **Fine scan (NCC, 1 s probe).** Around each coarse region (±15 s), a
   1 s probe at 1 s steps is scored with **proper normalized
   cross-correlation** (NCC, see below) at NCC > 0.55. Hits are chained
   (gaps ≤ 2 s) and the chains touching the coarse region define the
   region — chaining keeps a sensitive NCC probe from grabbing a
   neighbouring region inside the ±15 s margin. Probes below RMS 0.02 are
   skipped: NCC normalizes away loudness, so near-silent noise would
   produce spurious scores. If no NCC chain matches (e.g. splice from a
   different recording), the scan falls back to the q-based path: a 4 s
   probe at q > 0.15, retried with the 1 s probe at q > 0.10 for
   fragmentary splices. Regions with no fine match are discarded.

5. **Boundary refinement (0.25 s grid).** Each edge is re-located with a
   1 s probe stepped at 0.25 s over ±5 s of the edge, scored with NCC >
   0.55 on the NCC path (threshold scaled by √(1 s / 4 s) on the q fallback
   path). The start edge becomes the first matching probe position, the
   end edge the last one plus the probe length. This moves each boundary
   from ~1–3 s off to ~half a second of the true splice.

6. **Micro refinement (0.10 s grid, ramp extrapolation).** A 1 s probe
   stepped at 0.10 s over ±0.30 s of each refined edge samples the
   correlation *ramp* (NCC on the NCC path, q on the fallback). A
   least-squares line fitted to the ramp is extrapolated to the local
   noise floor: the floor crossing is the true **content** boundary
   (start edge = floor crossing + probe length, since the probe just
   starts to contain matching content there; end edge = the crossing
   itself). Falls back to linear interpolation of the threshold crossing,
   then to the stage-5 edge, when the ramp is not sampled well. Net effect:
   cuts land within ~0.1 s of the splice.

7. **Whisper confirmation.** At the region midpoint, a 10 s window is
   language-detected: `ja` with probability ≥ 0.5 **and** ≥ 3
   transcribed characters → `confirmed-japanese`. Otherwise
   `needs-review` — typically **shared music** (the same track in both
   versions correlates, but is not Japanese speech). With `--no-whisper`,
   regions come out `unverified`.

8. **Margin, merge, kept.** Each cut gets ±`--margin` s (default 0.5, pure
   headroom so playback doesn't graze the splice edge), cuts closer than
   0.5 s are merged, and `kept` is computed as the complement over the
   video duration. `needs_review` regions stay in `kept` unless
   `--skip-review` was used — cutting them would skip shared music too.

Regions shorter than 3 s after refinement are discarded.

## Output format (`<video>.cuts.json`)

```json
{
  "video": "/path/to/episode.mkv",
  "generated": "2027-01-01T10:00:00",
  "video_duration_s": 1476.9,
  "target_stream": "a:1",
  "reference_stream": "a:0",
  "stream_roles": "a:0=ja(2.42) a:1=fr(2.93) (windows 0s/2min/10min)  -> streams swapped vs assumption",
  "method": "cross-correlation vs reference track: …",
  "skip_review": false,
  "censored": [
    {"start": 0.644, "stop": 90.354, "status": "confirmed-japanese", "note": "ja(0.94) at 00:45.00"}
  ],
  "needs_review": [
    {"start": 125.43, "stop": 154.27, "status": "needs-review", "note": "language=en(0.33) at 02:19.00"}
  ],
  "kept": [
    {"start": 0.0, "stop": 0.0}, …   /* complement of the cut regions */
  ]
}
```

- `censored` / `needs_review` boundaries already include the margin.
- `needs_review` is always recorded (regardless of `--skip-review`), so
  `json2xspf.py --review` and manual listening review work on any JSON.
- `kept` is authoritative for `credits-edit.sh`: it consumes `kept`
  directly (clipping to the movie window), falling back to the complement
  of `censored` if `kept` is absent.
- `json2xspf.py` ignores `kept` and recomputes it from
  `censored` (+ `needs_review` with `--review`) — the margin is already in
  the JSON values, so the result matches `kept`.

`status` values: `confirmed-japanese`, `needs-review`, `unverified`
(no whisper). `confirmed-japanese` and `unverified` are cut candidates;
`needs-review` is not (by default).

## Performance

For a ~25 min episode on this machine: extraction ~30 s, coarse 1 ~3 min,
coarse 2 ~1 min, coarse 3 ~1 min, then a few seconds per candidate region
(fine + refine + micro + whisper). **Total ≈ 25–30 min per episode.**
Folder runs are sequential and interruptible: finished videos keep their
`.cuts.json` and are skipped on re-run. (For comparison, a 150-episode
season is a ~40 h unattended run.)

## Known limitations

- **Splices starting with silence or music**: the correlation ramp starts
  at the first correlated *speech*, so the start edge can land a few
  seconds after the true splice point.
- **Whisper only samples the midpoint** (one 10 s window) of a region; a
  region is as confirmed as that sample.
- **The 1 s coarse pass is noisier**: shared music and similar-sounding
  dialogue produce extra candidates (typically 5–10 per episode). The
  whisper check is the safety net that rejects them into `needs_review`;
  the cost is a handful of extra whisper calls, not wrong cuts.
- **`--margin` is headroom, not precision**: 0.5 s is conservative; it can
  be lowered (e.g. 0.2) for tighter cuts at the risk of grazing splice
  edges.
- Boundaries of *confirmed* regions are good to ~0.1 s (micro-refined);
  regions that whisper rejects are not boundary-checked further — they are
  only ever listed for review, not cut.

## Threshold reference

| Stage | Probe | Step | Threshold (q) |
|---|---|---|---|
| coarse 1 | 8 s | 2 s | 0.20 (`--coarse-th`) |
| coarse 2 | 4 s | 2 s | 0.15 |
| coarse 3 | 1 s | 2 s | 0.10 |
| fine scan (NCC) | 1 s | 1 s | 0.55 (`--ncc-th`), chains touching the coarse region; probes with RMS < 0.02 skipped |
| fine scan (q) | 4 s | 1 s | 0.15 (`--fine-th`), q fallback when NCC finds nothing |
| fine fallback | 1 s | 1 s | 0.10 |
| refine (NCC / q) | 1 s | 0.25 s | 0.55 (`--ncc-th`) / `fine_th × √¼` |
| micro refine (NCC / q) | 1 s | 0.10 s | same threshold, then floor extrapolation |

Alignment search window: ±30 s of the reference around each probe position.
Region merging: gaps ≤ 6 s, minimum region 3 s.

## Changelog (pipeline evolution)

1. Initial: single 8 s coarse pass + 4 s fine scan + whisper.
2. **Role check** moved to a 3-window vote (0 s / 2 min / 10 min) —
   single-window checks failed on episodes whose opening is Japanese on
   both tracks (City Hunter S01E06).
3. **4 s coarse-2 pass** — splices shorter than the 8 s probe were
   invisible to it (a ~7 s splice peaked at q 0.14 < 0.20).
4. **0.25 s refine + 0.10 s micro-refine** (least-squares ramp
   extrapolation to the noise floor) — boundaries went from ~1–3 s off to
   ~0.1 s.
5. **1 s coarse-3 pass + 1 s fine-scan fallback** — fragmentary splices
   (same scene, different edit) only match in ~1 s fragments; longer
   probes never align them.
6. **`merge_regions` sort fix** — unsorted multi-pass input let a late
   region be swallowed into the wrong neighbour.
7. **Folder mode** — recursive processing, skip existing `.cuts.json`,
   `--force`, error-continue, single model load; stream auto-swap made
   per-video so roles no longer leak between files.
8. **`needs_review` recording fix** — review regions were only written to
   the JSON with `--skip-review`; now recorded in all modes.
9. **NCC fine/refine/micro stages** — proper per-lag normalized
   cross-correlation replaces `q` there: quiet splice tails next to loud
   passages no longer collapse (a tail scoring NCC 0.93 scored q 0.04),
   and peak picking can no longer lock onto a loud wrong alignment.
   Coarse passes and the q path are kept as fallback. Also fixed
   `merge_regions` not sorting its first element (a region earlier than
   `regs[0]` could be swallowed with its start lost).
