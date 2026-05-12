# Why we built LoRA Data Prep

## The pain

Dan: "I don't know how to develop a LORA. Can you create a program that will take our 10, 5 min clips and cut out the snips we need to input to the LORA?"

Training a Wan 2.2 video LoRA needs short (2-4 sec), in-focus, on-subject snippets. The raw input is ~10 x 5-min source clips per actor — call it ~50 minutes of footage. Most of those minutes are unusable for training: off-subject cutaways, blurry pans, awkward transition frames, scenes where the subject isn't in frame, scenes where someone else is.

Doing this by hand:

1. Open each source clip in a video editor
2. Scrub through 5 minutes looking for in-focus, on-subject moments
3. Mark cut points
4. Export 30-ish 3-sec snippets per clip
5. Write a caption sidecar for each
6. Repeat for 10 source clips = 50 min of scrubbing per actor

That's an afternoon per actor. Doesn't scale to a casting roster.

## What we tried first

- Manual scrub-and-cut in DaVinci / Premiere — works but is the pain above.
- Random fixed-interval slicing (every 3 sec) — produces too much garbage: blurry frames, missing-subject frames, awkward shot-boundary cuts.
- Scene-detection alone (PySceneDetect) — gets shot boundaries right but doesn't filter for sharpness or subject identity. Every actor crop, every background plate, gets equal weight.

## Why those didn't work

Manual is the obvious pain. Pure random slicing produces ~70% trash that has to be hand-culled anyway (no time saved). Scene detection alone solves the *cut* problem but not the *quality* or *identity* problems — and identity matters: training data for actor A should not include 3-sec snippets where actor A is off-screen.

## What this does instead

Three-stage local pipeline:

1. **Cut** — PySceneDetect finds shot boundaries; slice each shot into 3-sec candidates.
2. **Filter for sharpness** — OpenCV Laplacian variance on 5 sampled frames per candidate; drop the blurry ones.
3. **Filter for identity** — InsightFace embedding match against a reference image set (5-20 stills of the subject); drop candidates where max similarity across sampled frames falls below threshold. If no reference set provided, fall back to face-presence-only (any face = keep).

Output: a folder of `<subject>_NNN.mp4` + `<subject>_NNN.txt` caption stub + `<subject>_NNN.json` metadata sidecar — drop-in ready for musubi-tuner or diffusion-pipe.

Targets ~30 clips per source video (capped to prevent over-representation of any single clip). Across 10 source clips that's ~300 candidates surfaced; user reviews, keeps the winners, discards the rest. Cuts the scrub-and-cut afternoon down to a 20-minute review pass.

## Anti-goals

- **Not** a LoRA trainer. Output feeds musubi-tuner / diffusion-pipe; those do the training.
- **Not** an auto-captioner. v0.0.1 writes a caption stub containing just the subject name. Auto-captioning (CogVLM2, JoyCaption) is v0.0.2.
- **Not** a video editor. No timeline, no trimming UI. Filter + extract + move on.
- **Not** cloud-anything. AI Actor project standing rule: nothing leaves the building. One-time HuggingFace model-weight downloads (InsightFace `buffalo_l`) are local-thereafter; no runtime API calls.
- **Not** trying to be a polished product. Tkinter forms app + CLI. If it works, ship.

## Why this is a separate tool from NarrativeStitcher / MultiClipGenerator

NarrativeStitcher + MultiClipGenerator are **inference-side** (workflow generation for ComfyUI render). LoRADataPrep is **training-side** (data prep for LoRA training). Different stage of the pipeline, different dependencies (PySceneDetect, InsightFace vs. ComfyUI workflow JSON), different audience (training engineer vs. creative director). Keeping them separate keeps each tool small.

## Established

2026-05-11 — Dan kicking off the AI actor POC. First target: Young Ginger Lynn LoRA from ~10 x 5-min source clips. If the pipeline produces a usable LoRA from this input, the casting roster expands.

## v0.0.2 evolution — face-bootstrap + SOLO span detection

Same day, the v0.0.1 pain point surfaced: it required the user to externally source reference images of the subject (manual screenshots + cropping). For each new actor, that was a tedious afternoon. Dan's reframe: "We'll have a folder of ginger faces. The program will look frame by frame for starting and ending clips of solo ginger + face & not other person. It will then cut those scenes into clips for review."

v0.0.2 makes the source video its own reference data source. Phase 1 extracts and clusters faces from the source; the user culls non-target faces in File Explorer (deleting the wrong faces, keeping the right ones). Phase 2 uses the survivors as the reference set and detects continuous SOLO target spans (YOLO person count = 1 + InsightFace match), routing strict spans to `tier1/` and relaxed (minor co-star area) spans to `tier2/`. Output is variable-length scene spans, not arbitrary fixed-duration windows — natural for review and natural for training.

Dan also accepted that "rando legs in frame" is sometimes acceptable training input, which is what the tier2/relaxed branch covers. Tier1 stays the clean backbone; tier2 supplements if tier1 yield is too low.

## v0.0.3 evolution — crop-to-target + reject-overlap

Same day, looking at tier2 yield from v0.0.2's relaxed mode, Dan flagged a different angle on the contamination problem: "I see a lot of clips where it's possible to use the top, bottom, left, or right but not two of those. I'm trying to figure out some way to remove the stuff we don't want and preserve the stuff we do want."

First proposal: mask out non-target persons by greying them out. Pushback: greying everything-but-target bakes a "ginger_lynn = grey background" bias into the LoRA, which then bleeds into inference outputs as halos, grey patches, and unnatural void regions. A subsequent refinement ("mask only the co-star body, keep the rest of the scene") improves things but still leaves a grey-blob pattern the LoRA learns as part of identity.

The real insight was hidden in Dan's framing: "top, bottom, left, or right but not two of those" describes **spatial separation**, which is a crop problem, not a mask problem. If the target is in one quadrant and the co-star is in another non-overlapping quadrant, you don't need to mask anything — you crop the frame to just the target's region and the co-star leaves the frame entirely. No mask edges, no grey patches, no bias. Natural background preserved (just less of it).

v0.0.3 adds **`--crop-to-target`** to the `spans` subcommand: per surviving span, compute the union of the target's YOLO person bboxes across all SOLO frames in the span, add a configurable margin, clamp to source frame bounds, evenize for libx264, and apply via ffmpeg's `crop` filter. Output: variable-aspect clips focused on the target. Co-stars in spatially-separated regions are dropped from the frame entirely.

Companion flag **`--reject-overlap`** addresses the cases where directional crop CAN'T help: frames where the target's bbox physically intersects another person's bbox (bodies touching, lap-sitting, embracing). Those frames are unsalvageable for clean identity training — no rectangular crop isolates the target. v0.0.3 in relaxed mode optionally drops those frames to NOT_SOLO instead of trying to keep them as tier2.

What this combination buys: cleaner tier2 training data when used together with relaxed mode. Tier2 spans now look like "Ginger in her natural spatial region, no co-star pixels in frame" — almost as clean as tier1, drawn from much more of the source catalog.

What it doesn't solve: target-occluded-by-co-star frames (her body is in frame but partially blocked). Video inpainting (ProPainter / E2FGVI) could salvage those — parked for v0.0.4 if the v0.0.3 yield still isn't enough.

## v0.0.5 evolution — algorithm correction (MaxMin diversity per person)

First v0.0.4 STEP 1 smoke test ran on real Ginger source: 150 face candidates collected, only **8 saved** (1 representative per detected person), of which **~1 was Ginger.** Dan diagnosed the algorithm objective was inverted.

The v0.0.4 "cluster + keep one representative per cluster" pattern is dataset *deduplication* — used in ML data prep to slim training sets by dropping near-duplicates. The objective there is "show me one example per distinct thing." For face bootstrap that's exactly wrong: we want the opposite — **many examples of each person we care about, especially the target.**

Dan's reframing: "give me 50 2% different looks of every different person you can find in these tapes." For each detected person, keep N maximally-distinct faces. For Ginger (the target), that gives a usable reference set. For co-stars, you delete those subfolders during cull.

This is the **surveillance gallery-enrollment pattern.** CCTV, border control, casino face-recognition, and the federal NIST FRVT methodology all use exactly this: build N maximally-varied reference faces of a subject across available footage. Algorithm name: **farthest-point sampling** (a.k.a. **MaxMin / k-center greedy**). Used widely in active learning, coreset selection, recommendation diversity, 3D point-cloud subsampling. Standard tool.

The fix in v0.0.5: keep the DBSCAN-by-person stage (still want to know which detected face goes with which person), but replace "pick the sharpest representative per cluster" with "MaxMin-select up to N maximally-distinct faces per cluster." Output goes into per-person subfolders so the cull operation is "delete the wrong subfolders" instead of "delete the wrong files." Threshold auto-scales to 1/N (N=50 → 0.02 cosine-distance), so as the user requests more faces per person, the diversity bar lowers proportionally.

What we kept across the redesign: same DBSCAN clustering pass (with looser eps=0.55 to stop over-splitting same person across angle/lighting variations), same per-video sampling pipeline, same downstream tier1/tier2 span detection. Just swapped the within-cluster sampling step.

Side fixes bundled into v0.0.5: launcher priority chain (was using bare `python` which hits system Python with no deps), `scenedetect[opencv]` → `scenedetect` in requirements.txt (the `[opencv]` extra was dropped in PySceneDetect 0.7).
