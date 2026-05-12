# LoRA Data Prep

Local-only tool for cutting long source videos into short training-ready snippets for Wan 2.2 video LoRA training (musubi-tuner / diffusion-pipe input format).

## What this is NOT

- Not a LoRA trainer (output feeds musubi-tuner / diffusion-pipe)
- Not a video editor (no timeline UI)
- Not an auto-captioner (writes a caption stub with just the subject name; auto-captioning is v0.0.3)
- Not cloud-anything (all local; first-run model downloads are the only network touches)

## What this IS

A two-surface tool (Tkinter GUI + CLI) wrapping a **two-phase local pipeline**:

```
PHASE 1  source videos → InsightFace detect → DBSCAN cluster-dedupe → top-N face crops
         user manually deletes non-target faces in File Explorer

PHASE 2  source videos → YOLO person count + InsightFace match per frame
         → SOLO target span detection (run-length encode with gap tolerance)
         → tier1/ (strict solo target) and tier2/ (relaxed, minor co-star OK)
         → ffmpeg extract with caption + metadata sidecars
```

Phase 1 eliminates the "where do I get reference images of the subject?" problem — the source video bootstraps its own reference set.

## Pipeline diagram

```
                     STEP 1 — cluster by person + MaxMin-diversify per cluster
   ┌──────────────────────────────────────────────────────────────────────┐
   │ source/  →  sample @ N Hz  →  InsightFace detect faces              │
   │          →  DBSCAN cluster by PERSON (cosine eps=0.55)               │
   │          →  WITHIN each cluster: MaxMin (farthest-point) sampling    │
   │             to keep up to --per-person-count maximally-distinct      │
   │             faces, bounded below by --min-diversity threshold        │
   │          →  save to per-person subfolders:                           │
   │             working/faces/person_00/face_001.png … face_NNN.png      │
   │             working/faces/person_01/face_001.png …                   │
   │             working/faces/person_02/…                                │
   └──────────────────────────────────────────────────────────────────────┘

                     ↓  USER deletes non-target person_NN/ subfolders

                     STEP 2 — SOLO span extraction
   ┌──────────────────────────────────────────────────────────────┐
   │ working/faces/  →  averaged reference embedding              │
   │                    (walks subfolders recursively)            │
   │ source/  →  sample @ M fps                                   │
   │          →  YOLO person count   ┐                            │
   │          →  InsightFace match    ├→ label SOLO_STRICT /      │
   │                                  │   SOLO_RELAXED / NOT_SOLO │
   │          →  run-length-encode SOLO frames into spans         │
   │             (gap tolerance, min span length)                 │
   │          →  ffmpeg extract per span                          │
   │          →  working/extracted/tier1/<subject>_NNN.{mp4,txt,json}
   │             (relaxed) working/extracted/tier2/...            │
   └──────────────────────────────────────────────────────────────┘
```

## What STEP 1 actually produces — read this before running

STEP 1 does **not** give you one folder of N faces. It gives you **one folder per detected person**, each containing up to `--per-person-count` maximally-diverse faces of that person.

This matters because the cull workflow then becomes "delete the wrong **folders**" instead of "delete the wrong **files**" — a 5-click decision instead of a 200-click decision.

### Folder structure after STEP 1

For a source of 5 video clips containing the target subject (e.g. Ginger) plus several co-stars:

```
working/faces/
   person_00/                 ← largest detected person (most on-screen time)
      face_001.png            sharpest face crop in this person's cluster
      face_002.png            most-different from face_001 (MaxMin pick #2)
      face_003.png            most-different from {face_001, face_002}
      ...
      face_050.png            (default per-person-count = 50; capped at
                               diversity threshold)
   person_01/                 ← second person (could be a co-star, could be the target)
      face_001.png …
      face_NNN.png
   person_02/
      …
   person_07/
   _extraction_log.json       per-person counts + per-video stats + parameters
```

**Each person_NN/ folder is a different person detected by face embedding clustering.** Pictures in the same folder = same person (the algorithm believes), at different angles / expressions / lighting / hairstyles within whatever variation the source contained.

### Identifying which folder is your target

Open `working/faces/` in File Explorer with thumbnail preview enabled. **Look at `face_001.png` in each subfolder.** That's the sharpest face in that person's cluster — a reliable identity preview.

You'll see, at a glance:

```
person_00/face_001.png   →  this is Ginger
person_01/face_001.png   →  this is a male co-star
person_02/face_001.png   →  this is another co-star
person_03/face_001.png   →  background bartender or similar
person_04/face_001.png   →  another female actor
...
```

Delete the wrong folders. Done. STEP 2 reads `working/faces/` recursively and finds only the surviving (= target) faces.

### How `--per-person-count` controls what you get

`--per-person-count N` is the **target ceiling**, not a floor. The algorithm tries to give you N maximally-distinct faces of each detected person. It will give you fewer if:

- The person doesn't have N visually-different faces in the source (e.g., a background extra only on screen 4 seconds at one angle → maybe 2-3 faces, not 50)
- The diversity threshold `--min-diversity` (auto = 1/N) gets hit before reaching N (no more candidate faces are "different enough" from those already picked)

Typical yield for the **target subject** (the person with the most on-screen time across your source):

| `--per-person-count` | Typical target subject yield | Min diversity (auto = 1/N) |
|---|---|---|
| 30 | 25–30 faces | 0.033 cos-dist |
| 50 (default) | 40–50 faces | 0.020 cos-dist |
| 100 | 60–90 faces | 0.010 cos-dist |
| 200 | 80–150 faces | 0.005 cos-dist |

Diminishing returns past ~100 unless source has unusually high angle/expression variety. For most actor LoRA training, **40–80 distinct face crops is plenty** — going higher feeds the training set, but with progressively similar images that don't add much.

### How many person_NN/ subfolders to expect

Depends on the source. Rough heuristics:

```
Single solo actor source (e.g., interview, solo masturbation):  1–2 subfolders
Two-actor scenes (typical porn):                                 2–4 subfolders
Multi-actor scenes / orgies / cast videos:                       5–12 subfolders
Documentary / public-event footage:                              10–30+ subfolders
                                                                 (every background face counts)
```

If you see WAY more subfolders than you expected, two likely causes:

1. **`--person-eps` too strict** (default 0.55) — the same person is being split across multiple clusters due to angle/lighting variation. Loosen to 0.6 or 0.65 and re-run.
2. **`--min-face-size` too low** — small background faces are getting clustered separately. Raise from 80 to 120 to filter them out.

If you see FEWER subfolders than you expected (e.g., Ginger and a co-star merged into one cluster), the opposite — `--person-eps` is too loose. Tighten to 0.45-0.5.

### `--max-total` hard cap

If you have a source with 30 detected people and ask for 50 faces of each, that's potentially 1500 face crops written. `--max-total` (default 1000) is a safety cap on total disk writes. Processed in order of cluster size — largest clusters (which include your target) get served first, smaller ones may be truncated.

## Running it

### GUI (Windows, double-click)

```
C:\ComputerSource\LoRADataPrep\launch.bat
```

GUI workflow:

1. Pick **Source folder** (your long source videos)
2. Pick **Working folder** (will contain `faces/` and `extracted/`)
3. Type **Subject name** (e.g. `ginger_lynn`)
4. Click **Extract Face Crops** (STEP 1)
5. Click **Open Faces Folder** — File Explorer opens. Delete every face that is NOT the subject.
6. Pick **Mode** (strict or relaxed)
7. Click **Extract Spans** (STEP 2)
8. Review the output in `working/extracted/tier1/` (and `tier2/` if relaxed)

### CLI

```
# Phase 1
python extract_clips.py faces ^
  --source  C:\AIActorData\GingerLynn\source ^
  --output  C:\AIActorData\GingerLynn\faces ^
  --count   100

# ↓ user deletes non-target faces

# Phase 2 (strict)
python extract_clips.py spans ^
  --source     C:\AIActorData\GingerLynn\source ^
  --output     C:\AIActorData\GingerLynn\extracted ^
  --references C:\AIActorData\GingerLynn\faces ^
  --subject    ginger_lynn ^
  --mode       strict
```

### Requirements

- Python 3.10+ (3.14 OK; insightface needs MSVC Build Tools to compile)
- Packages from `requirements.txt`:

```
pip install -r requirements.txt
```

- ffmpeg (auto-detected: system PATH → imageio-ffmpeg bundle → Dan's ComfyUI venv → error)
- InsightFace `buffalo_l` weights (auto-downloaded on first use, ~280 MB, cached local)
- YOLOv8n weights (auto-downloaded on first use, ~6 MB, cached local)

## CLI flags

### `faces` subcommand

```
--source PATH              folder of source videos (mp4/mkv/avi/mov/webm/wmv)  required
--output PATH              folder for face_NNN.png crops                       required
--count INT                total budget of face crops to save                  default 100
--per-video-cap INT        max candidates per source video pre-cluster         default ceil(count*5/n_videos)
--sample-rate FLOAT        frames per second of source to analyze              default 2.0
--min-face-size INT        min face bbox edge (px)                             default 80
--no-cluster               disable DBSCAN; round-robin source-diverse instead  default cluster on
```

### `spans` subcommand

```
--source PATH              folder of source videos                              required
--output PATH              folder for tier1/ + tier2/                           required
--references PATH          folder of culled face crops (from `faces`)           required
--subject NAME             filename prefix + caption stub                       required
--mode strict|relaxed      strict = solo target only; relaxed = + minor co-star default strict
--sample-fps FLOAT         frames per second to analyze                         default 4.0
--min-span-sec FLOAT       drop spans shorter than this                         default 2.0
--max-gap-sec FLOAT        tolerated NOT_SOLO gap inside a span                 default 0.5
--match-threshold FLOAT    cosine similarity floor                              default 0.4
--min-face-size INT        min face bbox edge (px)                              default 80
--max-other-person-area F  relaxed mode: max frame fraction for non-target      default 0.15
--reject-overlap           relaxed mode: drop frames where target+co-star bbox  off by default
                           IoU > 0 ("bodies touching")
--crop-to-target           crop output clips to union of target person bboxes   off by default
                           across the span (drops out-of-region co-stars)
--crop-margin FLOAT        crop mode: % margin around target union bbox         default 20.0
--crop-min-dim INT         crop mode: skip crop if W or H < this (px)           default 256
--fps-target INT           output mp4 fps                                       default 24
```

## Output format

### Phase 1 output

```
working/faces/
  face_001.png          face crop with 30% margin around InsightFace bbox
  face_002.png
  ...
  face_NNN.png          (up to --count of them)
  _extraction_log.json  stats: n_candidates, n_clusters, per-video breakdown
```

User opens `working/faces/` in File Explorer with preview pane enabled, deletes every face that is NOT the subject. Leftover faces = the reference set.

### Phase 2 output

For `--subject ginger_lynn` in **strict** mode:

```
working/extracted/
  tier1/
    ginger_lynn_001.mp4    variable-length span (the natural SOLO scene)
    ginger_lynn_001.txt    caption stub: "ginger_lynn"
    ginger_lynn_001.json   metadata: tier, source, start_sec, end_sec, labels,
                                     sim_max, sim_mean, mode, sample_fps, threshold
    ...
  _summary.json            overall stats: per-video, frame counts, span counts
```

In **relaxed** mode, additionally:

```
  tier2/
    ginger_lynn_NNN.mp4    span where SOME frames had minor co-star presence
    ...
```

Tier 1 is the cleanest training data. Tier 2 is acceptable supplement if Tier 1 yield is too low. Drop both into musubi-tuner / diffusion-pipe as your training dataset; review and prune borderline tier2 clips first.

## Limitations / known gaps (v0.0.3)

- **Caption stub only.** Every `.txt` contains just the subject name. Real captioning (CogVLM2, JoyCaption) is v0.0.4.
- **Face-not-visible frames are still dropped.** If the target's face goes off-screen but their body is the prominent figure, the clip is lost. Body re-identification (torchreid) is v0.0.4.
- **Crop is static per span, not dynamic.** Crop window is the union bbox across all SOLO frames of the span. If the target moves a lot within a span, the crop ends up wide. Per-frame dynamic crop (smooth tracking pan) is v0.0.4.
- **Hardcoded ffmpeg fallback path.** Dan's ComfyUI venv path baked in. Moves to `config.ini` in v0.0.4.
- **YOLO and InsightFace run sequentially per frame.** Could be batched / parallelized for ~2-4× throughput; v0.0.4.
- **No image LoRA mode.** Output is always video clips. SDXL/Flux still LoRAs need a `--stills` mode; v0.0.4.
- **No video inpainting** for salvaging frames where target and co-star physically overlap. ProPainter is v0.0.4 territory.
- **Tkinter ugly.** Forms app, not polished. Switch to PyQt/Gradio if appearance matters later.

## See also

- `WHY.md` — origin story
- `CONTEXT.md` — architecture + pipeline-stack positioning
- `CHANGELOG.md` — version history
- `..\NarrativeStitcher\` — inference-side sister tool (workflow generation)
- `..\MultiClipGenerator\` — inference-side sister tool (GUI over NarrativeStitcher)
- `..\comfyui-reference\` — ComfyUI knowledge base
