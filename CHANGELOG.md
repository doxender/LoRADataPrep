# Changelog — LoRADataPrep

Newest entries on top.

---

## v0.0.1 — 2026-05-11 — Initial CLI + Tkinter GUI

**By:** Claude in session with Dan.

**Context:** Dan kicking off the AI actor POC: "I don't know how to develop a LORA. Can you create a program that will take our 10, 5 min clips and cut out the snips we need to input to the LORA?" First target: Young Ginger Lynn LoRA from ~10 x 5-min source clips. Training-side data prep — first tool in `C:\ComputerSource\` on the training side (everything prior is inference-side).

**Shipped:**

- `WHY.md` (origin story per standing rule)
- `CONTEXT.md` (architecture, pipeline-stack positioning, hardcoded paths)
- `README.md` (user quickstart + CLI flags + output format + known gaps)
- `CHANGELOG.md` (this file)
- `requirements.txt` (opencv, scenedetect, imageio-ffmpeg, insightface, onnxruntime, numpy)
- `extract_clips.py` (CLI core, ~300 lines)
- `lora_data_prep.py` (Tkinter GUI wrapper, ~250 lines)
- `launch.bat` (one-click Windows GUI launcher)
- `.gitignore`

**Capabilities:**

- PySceneDetect (ContentDetector) shot detection on each source video
- 3-sec candidate slicing aligned to shot boundaries
- OpenCV Laplacian-variance sharpness filter (5 frames per candidate, mean threshold)
- InsightFace `buffalo_l` identity matching: reference image folder -> averaged embedding -> cosine similarity vs candidate frames; configurable threshold
- Face-presence-only fallback (OpenCV Haar) when no reference set provided
- ffmpeg detection chain: system PATH -> imageio-ffmpeg bundle -> hardcoded ComfyUI-venv fallback
- ffmpeg clip extraction: libx264 crf 18 fast preset, audio stripped, target fps configurable
- Per-clip caption stub (`.txt` with subject name) + metadata sidecar (`.json` with source/start/end/sharpness/match score/shot idx)
- `_summary.json` overall stats: per-file kept/dropped + drop-reason histogram
- `max_clips_per_video` cap to prevent over-representation of any single source
- Tkinter GUI: source folder, output folder, subject name, optional reference folder, all extraction settings as form fields, scrollable log streaming subprocess stdout, Open Output Folder button, Start button disabled during run

**Hardcoded paths (move to `config.ini` in v0.0.2):**

```
ffmpeg fallback     C:/Users/danox/Documents/ComfyUI/.venv/Lib/site-packages/
                    imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe
```

**Open for v0.0.2:**

- Auto-captioning via local CogVLM2 or JoyCaption (replaces caption stub)
- `config.ini` for paths instead of hardcoding
- `onnxruntime-gpu` for InsightFace acceleration (5090 sits idle today)
- Clustering-based diversity sampling (avoid 30 near-identical clips from one long shot)
- Image LoRA mode (output stills instead of clips for SDXL / Flux LoRAs)
- Per-shot crop / framing normalization (face-centered, consistent aspect)
- Drag-to-reorder reference image priority in GUI
- Optional GPU ffmpeg encode (h264_nvenc) for large batches
- Preview pane: thumbnail grid of surviving clips before committing extraction

**Not tested:** end-to-end run not validated in this session (no source videos exercised yet); Dan to launch and verify on Ginger Lynn input set. Import + syntax checked clean.
