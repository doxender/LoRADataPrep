# LoRA Data Prep

Local-only tool for cutting long source videos into short training-ready snippets for Wan 2.2 video LoRA training (musubi-tuner / diffusion-pipe input format).

## What this is NOT

- Not a LoRA trainer (output feeds musubi-tuner / diffusion-pipe)
- Not a video editor (no timeline UI)
- Not an auto-captioner (v0.0.1 writes a caption stub with just the subject name; auto-captioning is v0.0.2)
- Not cloud-anything (all local; one-time InsightFace model download is the only network touch)

## What this IS

A two-surface tool (Tkinter GUI + CLI) wrapping a four-stage local pipeline:

```
source videos -> shot detection -> sharpness filter -> identity match -> ffmpeg cuts -> training-ready snippets
```

## Pipeline

```
For each source video:
  PySceneDetect (ContentDetector)   ->  shot boundaries
  For each shot of length >= min_scene:
    Slice into 3-sec candidates aligned to shot start
    For each candidate:
      Sample 5 evenly-spaced frames
      Mean Laplacian variance (OpenCV)             ->  drop if < min_sharpness
      InsightFace embedding match vs reference set  ->  drop if max(cosine_sim) < match_threshold
      (no reference set: drop if < 2 of 5 frames contain any face)
      ffmpeg -> <subject>_NNN.mp4 (libx264 crf 18 fast, no audio, target fps)
      <subject>_NNN.txt          caption stub (subject name)
      <subject>_NNN.json         metadata sidecar (source, start, end, sharpness, match score, shot idx)
    Cap at max_clips per source video.
Write _summary.json with overall stats.
```

## Running it

### GUI (Windows, double-click)

```
C:\ComputerSource\LoRADataPrep\launch.bat
```

### CLI

```
cd C:\ComputerSource\LoRADataPrep
python extract_clips.py --source <folder> --output <folder> --subject <name> [options]
```

### Example: Ginger Lynn POC

```
python extract_clips.py ^
  --source C:\ComputerSource\ai_actors\source_video\ginger_lynn ^
  --output C:\ComputerSource\ai_actors\training_data\ginger_lynn ^
  --subject ginger_lynn ^
  --references C:\ComputerSource\ai_actors\references\ginger_lynn ^
  --clip-duration 3.0 ^
  --max-clips 30 ^
  --min-sharpness 50 ^
  --match-threshold 0.4
```

### Requirements

- Python 3.10+
- Packages from `requirements.txt`:

```
pip install -r requirements.txt
```

- ffmpeg (auto-detected: system PATH -> imageio-ffmpeg bundle -> Dan's ComfyUI venv -> error)
- InsightFace `buffalo_l` weights (auto-downloaded on first run, ~280MB, cached local thereafter)

## CLI flags

```
--source PATH               folder of source videos (mp4/mkv/avi/mov/webm/wmv)    required
--output PATH               folder for extracted clips                            required
--subject NAME              subject name; used as filename prefix + caption stub  required
--references PATH           folder of reference images for identity match         optional
--clip-duration FLOAT       seconds per snippet                                   default 3.0
--min-scene FLOAT           min shot length to even consider                      default 2.0
--max-clips INT             cap per source video (prevents over-representation)   default 30
--min-sharpness FLOAT       min mean Laplacian variance to keep                   default 50.0
--min-face-size INT         min face bbox edge (px); smaller faces ignored        default 80
--match-threshold FLOAT     min cosine similarity to reference embedding          default 0.4
--fps-target INT            output fps                                            default 24
```

## Output format

For `--subject ginger_lynn` and 47 surviving clips:

```
output/
  ginger_lynn_001.mp4         3-sec clip, libx264 crf 18 fast, no audio, 24 fps
  ginger_lynn_001.txt         caption stub: "ginger_lynn"
  ginger_lynn_001.json        metadata: source, start_sec, end_sec, sharpness_mean,
                                        face_match_score, shot_idx
  ...
  ginger_lynn_047.mp4
  _summary.json               overall stats: source files, clips kept/dropped/drop reasons
```

Drop into musubi-tuner / diffusion-pipe as your training dataset. Hand-review the surviving clips and delete any that don't belong before training.

## Limitations / known gaps (v0.0.1)

- **Caption stub only.** Every `.txt` contains just the subject name. Real captioning (CogVLM2, JoyCaption) is v0.0.2.
- **CPU InsightFace.** `onnxruntime` (CPU) only. `onnxruntime-gpu` swap is v0.0.2 — RTX 5090 sits idle.
- **Hardcoded ffmpeg fallback path.** Dan's ComfyUI venv path baked in. Moves to `config.ini` in v0.0.2.
- **No diversity sampling.** May surface 30 near-identical 3-sec snippets from a single long shot. Clustering pass is v0.0.2.
- **No crop / framing normalization.** Outputs are at source resolution. Aspect / face-centering pass is v0.0.2.
- **Synchronous CLI from the GUI.** GUI streams stdout but the CLI itself runs serially. Parallelism over source files is a future thing.
- **Tkinter ugly.** Forms app, not a polished product. Switch to PyQt/Gradio if appearance matters later.

## See also

- `WHY.md` — origin story
- `CONTEXT.md` — architecture + pipeline-stack positioning
- `CHANGELOG.md` — version history
- `..\NarrativeStitcher\` — inference-side sister tool (workflow generation)
- `..\MultiClipGenerator\` — inference-side sister tool (GUI over NarrativeStitcher)
- `..\comfyui-reference\` — ComfyUI knowledge base
