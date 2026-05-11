"""
extract_clips.py - LoRA Data Prep CLI core. v0.0.2.

Two-phase workflow via subcommands:

  faces   Phase 1: bootstrap a reference face set from the source itself.
          Sample source videos, detect faces, cluster-dedupe, save top-N
          distinct face crops to <output>/face_NNN.png. User manually
          opens that folder and deletes all non-target faces.

  spans   Phase 2: detect SOLO target spans across source videos.
          Per sampled frame: YOLO person count + InsightFace identity match
          vs. the (manually-culled) reference set. Run-length encode SOLO
          frames into variable-length spans, tier-route into
          tier1/ (strict solo target) and tier2/ (relaxed; minor co-star OK),
          extract via ffmpeg with caption + metadata sidecars.

Both phases share the IdentityMatcher (InsightFace buffalo_l, CPU or CUDA),
ffmpeg detection chain, and sharpness scoring.

See README.md / CONTEXT.md for full documentation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2  # type: ignore
import numpy as np  # type: ignore


VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

HARDCODED_FFMPEG_FALLBACK = (
    r"C:/Users/danox/Documents/ComfyUI/.venv/Lib/site-packages/"
    r"imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe"
)

# YOLOv8 nano weights: ~6 MB auto-downloaded from Ultralytics on first use,
# cached locally thereafter at ~/.config/Ultralytics/ or working dir.
YOLO_MODEL_NAME = "yolov8n.pt"
COCO_PERSON_CLASS = 0


# --------------------------------------------------------------------------- #
# ffmpeg detection
# --------------------------------------------------------------------------- #

def find_ffmpeg() -> str:
    """Return path to an ffmpeg binary or raise."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        path = imageio_ffmpeg.get_ffmpeg_exe()
        if path and Path(path).exists():
            return path
    except Exception:
        pass
    if Path(HARDCODED_FFMPEG_FALLBACK).exists():
        return HARDCODED_FFMPEG_FALLBACK
    raise RuntimeError(
        "ffmpeg not found. Tried: system PATH, imageio_ffmpeg bundle, "
        f"hardcoded fallback ({HARDCODED_FFMPEG_FALLBACK}). "
        "Install ffmpeg or `pip install imageio-ffmpeg`."
    )


# --------------------------------------------------------------------------- #
# Sharpness
# --------------------------------------------------------------------------- #

def laplacian_variance(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def iou(b1: np.ndarray, b2: np.ndarray) -> float:
    """Intersection over union for two [x1, y1, x2, y2] boxes."""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = float((x2 - x1) * (y2 - y1))
    a1 = float((b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = float((b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter + 1e-9)


# --------------------------------------------------------------------------- #
# InsightFace setup (shared between phases)
# --------------------------------------------------------------------------- #

_INSIGHT_APP = None  # module-level singleton; one-time init


def get_insightface():
    """Return a configured InsightFace FaceAnalysis app (singleton).

    Tries CUDAExecutionProvider first; falls back to CPU.
    """
    global _INSIGHT_APP
    if _INSIGHT_APP is not None:
        return _INSIGHT_APP

    from insightface.app import FaceAnalysis  # type: ignore

    providers: List[str] = []
    try:
        import onnxruntime as ort  # type: ignore

        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.append("CUDAExecutionProvider")
    except Exception:
        pass
    providers.append("CPUExecutionProvider")

    app = FaceAnalysis(name="buffalo_l", providers=providers)
    app.prepare(ctx_id=0 if providers[0] == "CUDAExecutionProvider" else -1,
                det_size=(640, 640))
    _INSIGHT_APP = app
    print(f"[insightface] providers: {providers}")
    return _INSIGHT_APP


def build_reference_embedding(reference_folder: Path,
                              min_face_size: int = 40) -> Optional[np.ndarray]:
    """Build a single averaged + re-normalized reference embedding from a
    folder of face images (the manually-culled output of `faces` phase, or
    the user's externally-supplied reference set).

    Returns None if no faces could be extracted.
    """
    app = get_insightface()
    embs: List[np.ndarray] = []
    images = sorted([
        p for p in reference_folder.iterdir()
        if p.suffix.lower() in IMAGE_EXTS
    ])
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        faces = app.get(img)
        if not faces:
            continue
        # pick largest face per image
        faces.sort(
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            reverse=True,
        )
        f0 = faces[0]
        w = f0.bbox[2] - f0.bbox[0]
        h = f0.bbox[3] - f0.bbox[1]
        if min(w, h) < min_face_size:
            continue
        embs.append(f0.normed_embedding)

    if not embs:
        return None
    avg = np.mean(np.stack(embs, axis=0), axis=0)
    norm = np.linalg.norm(avg) + 1e-9
    print(f"[reference] built from {len(embs)} image(s) in {reference_folder}")
    return avg / norm


# --------------------------------------------------------------------------- #
# ffmpeg clip extraction
# --------------------------------------------------------------------------- #

def extract_clip(ffmpeg: str, source: Path, start_sec: float, end_sec: float,
                 out_path: Path, fps: int,
                 crop_xywh: Optional[Tuple[int, int, int, int]] = None) -> bool:
    """Extract clip via ffmpeg. If crop_xywh = (x, y, w, h) is given, apply
    an ffmpeg crop filter (libx264 needs even W/H; caller is responsible
    for evenizing the values)."""
    duration = end_sec - start_sec
    if duration <= 0:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", str(source),
        "-t", f"{duration:.3f}",
        "-an",
    ]
    if crop_xywh is not None:
        x, y, w, h = crop_xywh
        cmd.extend(["-vf", f"crop={w}:{h}:{x}:{y}"])
    cmd.extend([
        "-r", str(fps),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        str(out_path),
    ])
    try:
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False
        )
        return result.returncode == 0 and out_path.exists()
    except Exception as e:
        print(f"[ffmpeg] error on {out_path.name}: {e}")
        return False


def evenize(v: int) -> int:
    """Round down to the nearest even integer (libx264 requirement)."""
    return v - (v % 2)


def union_bbox(bboxes: List[np.ndarray]) -> Optional[np.ndarray]:
    """Smallest [x1, y1, x2, y2] rectangle containing all given bboxes."""
    valid = [b for b in bboxes if b is not None]
    if not valid:
        return None
    x1 = min(float(b[0]) for b in valid)
    y1 = min(float(b[1]) for b in valid)
    x2 = max(float(b[2]) for b in valid)
    y2 = max(float(b[3]) for b in valid)
    return np.array([x1, y1, x2, y2], dtype=np.float64)


# --------------------------------------------------------------------------- #
# PHASE 1: Face crop extraction with cluster-dedupe
# --------------------------------------------------------------------------- #

OVERSAMPLE_FACTOR = 5  # extract 5x budget then cluster down to budget


def crop_face_with_margin(frame: np.ndarray, bbox: np.ndarray,
                          margin: float = 0.3) -> np.ndarray:
    """Crop a face region from frame with N% margin around bbox.
    bbox = [x1, y1, x2, y2] floats."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox.astype(int)
    bw = x2 - x1
    bh = y2 - y1
    mx = int(bw * margin)
    my = int(bh * margin)
    x1m = max(0, x1 - mx)
    y1m = max(0, y1 - my)
    x2m = min(w, x2 + mx)
    y2m = min(h, y2 + my)
    return frame[y1m:y2m, x1m:x2m].copy()


def collect_face_candidates(videos: List[Path], sample_rate: float,
                            per_video_cap: int,
                            min_face_size: int) -> List[Dict]:
    """Sample frames across all source videos; detect faces; return a list of
    candidate dicts:
        {"embedding": np.ndarray (512,),
         "crop": np.ndarray BGR,
         "sharpness": float,
         "source": str,
         "frame_time": float}
    """
    app = get_insightface()
    candidates: List[Dict] = []

    for vid in videos:
        cap = cv2.VideoCapture(str(vid))
        if not cap.isOpened():
            print(f"[faces] could not open {vid.name}")
            continue
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration = n_frames / fps if fps > 0 else 0.0
            if duration <= 0:
                continue

            step_sec = 1.0 / sample_rate if sample_rate > 0 else 0.5
            cap_count_before = len(candidates)
            t = 0.0
            while t < duration:
                if len(candidates) - cap_count_before >= per_video_cap:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                ok, frame = cap.read()
                if not ok or frame is None:
                    t += step_sec
                    continue
                faces = app.get(frame)
                for f in faces:
                    bw = f.bbox[2] - f.bbox[0]
                    bh = f.bbox[3] - f.bbox[1]
                    if min(bw, bh) < min_face_size:
                        continue
                    crop = crop_face_with_margin(frame, f.bbox)
                    if crop.size == 0:
                        continue
                    sharp = laplacian_variance(crop)
                    candidates.append({
                        "embedding": f.normed_embedding.copy(),
                        "crop": crop,
                        "sharpness": float(sharp),
                        "source": str(vid),
                        "frame_time": float(t),
                    })
                    if len(candidates) - cap_count_before >= per_video_cap:
                        break
                t += step_sec
            kept_here = len(candidates) - cap_count_before
            print(f"[faces] {vid.name}: collected {kept_here} face candidates")
        finally:
            cap.release()

    return candidates


def cluster_candidates(candidates: List[Dict],
                       max_keep: int,
                       eps: float = 0.4) -> List[Dict]:
    """DBSCAN-cluster candidates by embedding cosine distance; return one
    representative per cluster (the sharpest crop), up to `max_keep`.

    eps=0.4 is roughly the InsightFace "same person" boundary.
    """
    if not candidates:
        return []

    from sklearn.cluster import DBSCAN  # type: ignore

    embeddings = np.stack([c["embedding"] for c in candidates])
    db = DBSCAN(eps=eps, min_samples=1, metric="cosine").fit(embeddings)
    labels = db.labels_

    # group candidates by cluster label
    clusters: Dict[int, List[int]] = {}
    for i, lbl in enumerate(labels):
        clusters.setdefault(int(lbl), []).append(i)

    # representative per cluster = sharpest crop
    reps: List[Dict] = []
    for lbl, idxs in clusters.items():
        idxs.sort(key=lambda i: candidates[i]["sharpness"], reverse=True)
        rep = candidates[idxs[0]]
        rep["cluster_size"] = len(idxs)
        rep["cluster_label"] = lbl
        reps.append(rep)

    # sort by cluster size desc then sharpness desc; keep top max_keep
    reps.sort(key=lambda r: (r["cluster_size"], r["sharpness"]), reverse=True)
    print(f"[faces] {len(candidates)} candidates -> {len(reps)} clusters; "
          f"keeping top {min(max_keep, len(reps))}")
    return reps[:max_keep]


def naive_diversity_sample(candidates: List[Dict],
                           max_keep: int) -> List[Dict]:
    """Round-robin across source videos, sharpest-first within each video.
    Used when clustering is disabled."""
    if not candidates:
        return []
    by_source: Dict[str, List[Dict]] = {}
    for c in candidates:
        by_source.setdefault(c["source"], []).append(c)
    for src in by_source:
        by_source[src].sort(key=lambda c: c["sharpness"], reverse=True)

    kept: List[Dict] = []
    sources = list(by_source.keys())
    idx = {s: 0 for s in sources}
    while len(kept) < max_keep:
        progress = False
        for s in sources:
            if idx[s] < len(by_source[s]) and len(kept) < max_keep:
                kept.append(by_source[s][idx[s]])
                idx[s] += 1
                progress = True
        if not progress:
            break
    return kept


def cmd_faces(args: argparse.Namespace) -> int:
    """Phase 1: extract face crops with cluster-dedupe."""
    source_dir: Path = args.source
    output_dir: Path = args.output
    if not source_dir.exists():
        print(f"[error] source folder not found: {source_dir}", file=sys.stderr)
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted([
        p for p in source_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS
    ])
    if not videos:
        print(f"[error] no videos in {source_dir} (extensions: {sorted(VIDEO_EXTS)})",
              file=sys.stderr)
        return 2

    count: int = args.count
    per_video_cap: int = (args.per_video_cap
                          if args.per_video_cap is not None
                          else max(1, math.ceil((count * OVERSAMPLE_FACTOR) / len(videos))))
    sample_rate: float = args.sample_rate
    min_face_size: int = args.min_face_size
    do_cluster: bool = not args.no_cluster

    print(f"[setup] source: {source_dir}")
    print(f"[setup] output: {output_dir}")
    print(f"[setup] {len(videos)} source video(s)")
    print(f"[setup] count budget: {count}  per-video cap: {per_video_cap}  "
          f"sample rate: {sample_rate} Hz  min face px: {min_face_size}  "
          f"cluster: {do_cluster}")

    t0 = time.time()
    candidates = collect_face_candidates(
        videos=videos,
        sample_rate=sample_rate,
        per_video_cap=per_video_cap,
        min_face_size=min_face_size,
    )
    print(f"[faces] collected {len(candidates)} total face candidates "
          f"in {time.time() - t0:.1f}s")

    if not candidates:
        print("[faces] no faces detected anywhere; nothing to save", file=sys.stderr)
        return 4

    if do_cluster:
        kept = cluster_candidates(candidates, max_keep=count, eps=0.4)
    else:
        kept = naive_diversity_sample(candidates, max_keep=count)

    # write face_NNN.png files
    per_video_stats: Counter = Counter()
    for i, rep in enumerate(kept, start=1):
        out_path = output_dir / f"face_{i:03d}.png"
        cv2.imwrite(str(out_path), rep["crop"])
        per_video_stats[Path(rep["source"]).name] += 1

    log = {
        "subject_hint": "faces extracted; user culls in this folder before phase 2",
        "n_videos": len(videos),
        "n_face_candidates": len(candidates),
        "n_clusters_or_groups": len(kept),
        "n_saved": len(kept),
        "cluster_dedupe": do_cluster,
        "sample_rate_hz": sample_rate,
        "per_video_cap": per_video_cap,
        "min_face_size_px": min_face_size,
        "per_video_breakdown": dict(per_video_stats),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (output_dir / "_extraction_log.json").write_text(
        json.dumps(log, indent=2), encoding="utf-8"
    )
    print(f"\n=== PHASE 1 DONE ===")
    print(f"saved:    {len(kept)} face crops -> {output_dir}")
    print(f"per source video:")
    for k, v in per_video_stats.most_common():
        print(f"  {k}: {v}")
    print(f"\nNEXT: open {output_dir} in File Explorer, delete every face that "
          f"is NOT the target subject. Then run the `spans` subcommand.")
    return 0


# --------------------------------------------------------------------------- #
# PHASE 2: SOLO span detection
# --------------------------------------------------------------------------- #

# Frame labels
LBL_NOT_SOLO = "NOT_SOLO"
LBL_SOLO_STRICT = "SOLO_STRICT"
LBL_SOLO_RELAXED = "SOLO_RELAXED"


def label_frame(frame: np.ndarray, app, yolo,
                reference_embedding: np.ndarray,
                match_threshold: float,
                min_face_size: int,
                mode: str,
                max_other_person_area: float,
                reject_overlap: bool = False
                ) -> Tuple[str, float, int, float, Optional[np.ndarray]]:
    """Return (label, best_match_sim, person_count, other_person_area_frac,
    target_person_bbox).

    target_person_bbox is the YOLO person box associated with the matched
    target face (via max IoU between face bbox and person boxes), or None
    when no target was identified in this frame.

    If reject_overlap=True (only meaningful in relaxed mode), any frame
    where another person's bbox intersects the target's bbox (IoU > 0)
    is downgraded to NOT_SOLO — treating "bodies touching" as
    unsalvageable for clean training data.
    """
    h, w = frame.shape[:2]
    frame_area = float(h * w)

    # YOLO: person boxes
    results = yolo(frame, classes=[COCO_PERSON_CLASS], verbose=False)
    persons = []
    if results and len(results) > 0 and results[0].boxes is not None:
        for b in results[0].boxes:
            xyxy = b.xyxy[0].cpu().numpy()
            persons.append(xyxy)  # [x1, y1, x2, y2]
    person_count = len(persons)

    # InsightFace: faces + best match
    faces = app.get(frame)
    if not faces:
        return LBL_NOT_SOLO, 0.0, person_count, 0.0, None

    # find best matching face
    best_sim = 0.0
    best_face = None
    for f in faces:
        bw = f.bbox[2] - f.bbox[0]
        bh = f.bbox[3] - f.bbox[1]
        if min(bw, bh) < min_face_size:
            continue
        sim = float(np.dot(f.normed_embedding, reference_embedding))
        if sim > best_sim:
            best_sim = sim
            best_face = f

    if best_face is None or best_sim < match_threshold:
        return LBL_NOT_SOLO, best_sim, person_count, 0.0, None

    # identify which person box contains the matched face (best IoU);
    # serves as the target bbox for crop and overlap checks.
    target_bbox: Optional[np.ndarray] = None
    target_idx = -1
    if persons:
        face_bbox = np.array(best_face.bbox)
        ious = [iou(face_bbox, np.array(p)) for p in persons]
        target_idx = int(np.argmax(ious))
        target_bbox = np.array(persons[target_idx], dtype=np.float64)

    # Strict: exactly 1 person and that person matches
    if person_count == 1:
        return LBL_SOLO_STRICT, best_sim, person_count, 0.0, target_bbox

    # Multi-person: only relaxed mode can keep
    if mode != "relaxed":
        return LBL_NOT_SOLO, best_sim, person_count, 0.0, target_bbox

    # Reject-overlap: if target's box intersects any other person's box,
    # treat the frame as unsalvageable (bodies touching → can't isolate)
    if reject_overlap and target_bbox is not None and persons:
        for i, p in enumerate(persons):
            if i == target_idx:
                continue
            if iou(target_bbox, np.array(p)) > 0.0:
                return LBL_NOT_SOLO, best_sim, person_count, 0.0, target_bbox

    other_area_total = 0.0
    for i, p in enumerate(persons):
        if i == target_idx:
            continue
        other_area_total += (p[2] - p[0]) * (p[3] - p[1])
    other_frac = float(other_area_total / frame_area) if frame_area > 0 else 0.0

    if other_frac < max_other_person_area:
        return LBL_SOLO_RELAXED, best_sim, person_count, other_frac, target_bbox
    return LBL_NOT_SOLO, best_sim, person_count, other_frac, target_bbox


def run_length_encode_spans(
    frame_log: List[Tuple[float, str, float, int, float, Optional[np.ndarray]]],
    sample_fps: float,
    min_span_sec: float,
    max_gap_sec: float,
) -> List[Dict]:
    """Convert a sequential frame log into span dicts.

    frame_log entries: (frame_time, label, sim, person_count, other_frac,
                        target_bbox or None).

    A span is a maximal run of SOLO_STRICT or SOLO_RELAXED frames, allowing
    up to max_gap_sec contiguous NOT_SOLO frames internally (the gap is
    "swallowed" rather than breaking the span). Each surviving span also
    carries `target_bboxes` (list of bboxes for SOLO frames inside it) and
    `target_union_bbox` (union of those bboxes) for downstream crop use.
    """
    spans: List[Dict] = []
    cur: Optional[Dict] = None
    gap_count = 0
    max_gap_frames = max_gap_sec * sample_fps

    for entry in frame_log:
        t, lbl, sim, pcount, ofrac, tbbox = entry
        is_solo = (lbl == LBL_SOLO_STRICT or lbl == LBL_SOLO_RELAXED)
        if is_solo:
            if cur is None:
                cur = {
                    "start_sec": t,
                    "end_sec": t,
                    "frames": [entry],
                    "labels": Counter({lbl: 1}),
                    "sim_max": sim,
                    "sim_mean_n": 1,
                    "sim_mean_sum": sim,
                    "target_bboxes": [tbbox] if tbbox is not None else [],
                }
            else:
                cur["end_sec"] = t
                cur["frames"].append(entry)
                cur["labels"][lbl] += 1
                cur["sim_max"] = max(cur["sim_max"], sim)
                cur["sim_mean_n"] += 1
                cur["sim_mean_sum"] += sim
                if tbbox is not None:
                    cur["target_bboxes"].append(tbbox)
                gap_count = 0
        else:
            if cur is not None:
                gap_count += 1
                if gap_count > max_gap_frames:
                    # finalize span
                    if (cur["end_sec"] - cur["start_sec"]) >= min_span_sec:
                        spans.append(cur)
                    cur = None
                    gap_count = 0

    if cur is not None and (cur["end_sec"] - cur["start_sec"]) >= min_span_sec:
        spans.append(cur)

    # post-process: tier, mean sim, union bbox; strip per-frame heavy data
    for s in spans:
        s["tier"] = 1 if s["labels"].get(LBL_SOLO_RELAXED, 0) == 0 else 2
        s["sim_mean"] = (s["sim_mean_sum"] / s["sim_mean_n"]) if s["sim_mean_n"] > 0 else 0.0
        s["target_union_bbox"] = union_bbox(s["target_bboxes"])
        # strip transient accumulators (per-frame raw lists kept on the span
        # for cmd_spans to use; serializer downstream pops them)
        s.pop("sim_mean_sum", None)
        s.pop("sim_mean_n", None)

    return spans


def cmd_spans(args: argparse.Namespace) -> int:
    """Phase 2: SOLO span detection + ffmpeg cuts."""
    source_dir: Path = args.source
    output_dir: Path = args.output
    references_dir: Path = args.references
    subject: str = args.subject

    if not source_dir.exists():
        print(f"[error] source folder not found: {source_dir}", file=sys.stderr)
        return 2
    if not references_dir.exists():
        print(f"[error] references folder not found: {references_dir}", file=sys.stderr)
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)
    tier1_dir = output_dir / "tier1"
    tier2_dir = output_dir / "tier2"
    tier1_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "relaxed":
        tier2_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted([
        p for p in source_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS
    ])
    if not videos:
        print(f"[error] no videos in {source_dir}", file=sys.stderr)
        return 2

    try:
        ffmpeg = find_ffmpeg()
    except RuntimeError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 3
    print(f"[setup] ffmpeg: {ffmpeg}")
    print(f"[setup] source: {source_dir}")
    print(f"[setup] output: {output_dir}")
    print(f"[setup] references: {references_dir}")
    print(f"[setup] subject: {subject}")
    print(f"[setup] mode: {args.mode}  sample fps: {args.sample_fps}  "
          f"min span: {args.min_span_sec}s  max gap: {args.max_gap_sec}s  "
          f"match >= {args.match_threshold}")
    if args.mode == "relaxed":
        print(f"[setup] max other-person area frac: {args.max_other_person_area}")

    # reference embedding
    ref = build_reference_embedding(references_dir,
                                    min_face_size=max(40, args.min_face_size // 2))
    if ref is None:
        print(f"[error] no usable reference faces in {references_dir}", file=sys.stderr)
        return 4

    # YOLO
    print(f"[yolo] loading {YOLO_MODEL_NAME}...")
    from ultralytics import YOLO  # type: ignore

    yolo = YOLO(YOLO_MODEL_NAME)
    print(f"[yolo] device: {getattr(yolo, 'device', 'unknown')}")

    app = get_insightface()

    all_spans: List[Dict] = []
    global_counter = [0]
    per_video_stats: List[Dict] = []
    n_crops_applied = 0
    n_crops_skipped_small = 0

    t0 = time.time()
    for vid in videos:
        cap = cv2.VideoCapture(str(vid))
        if not cap.isOpened():
            print(f"[spans] could not open {vid.name}")
            continue
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration = n_frames / fps if fps > 0 else 0.0
            step_sec = 1.0 / args.sample_fps if args.sample_fps > 0 else 0.25
            if duration <= 0:
                continue
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            print(f"\n=== {vid.name} ({duration:.1f}s, {src_w}x{src_h}, "
                  f"~{int(duration / step_sec)} samples) ===")

            frame_log: List[Tuple[float, str, float, int, float, Optional[np.ndarray]]] = []
            t = 0.0
            n_solo_strict = 0
            n_solo_relaxed = 0
            n_total = 0
            while t < duration:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                ok, frame = cap.read()
                if not ok or frame is None:
                    t += step_sec
                    continue
                lbl, sim, pcount, ofrac, tbbox = label_frame(
                    frame=frame,
                    app=app,
                    yolo=yolo,
                    reference_embedding=ref,
                    match_threshold=args.match_threshold,
                    min_face_size=args.min_face_size,
                    mode=args.mode,
                    max_other_person_area=args.max_other_person_area,
                    reject_overlap=args.reject_overlap,
                )
                frame_log.append((t, lbl, sim, pcount, ofrac, tbbox))
                n_total += 1
                if lbl == LBL_SOLO_STRICT:
                    n_solo_strict += 1
                elif lbl == LBL_SOLO_RELAXED:
                    n_solo_relaxed += 1
                t += step_sec

            print(f"[{vid.name}] frames analyzed: {n_total}  "
                  f"solo_strict: {n_solo_strict}  solo_relaxed: {n_solo_relaxed}")

            spans = run_length_encode_spans(
                frame_log=frame_log,
                sample_fps=args.sample_fps,
                min_span_sec=args.min_span_sec,
                max_gap_sec=args.max_gap_sec,
            )
            print(f"[{vid.name}] spans found: "
                  f"tier1={sum(1 for s in spans if s['tier'] == 1)}  "
                  f"tier2={sum(1 for s in spans if s['tier'] == 2)}")

            for s in spans:
                s["source"] = str(vid)
                global_counter[0] += 1
                idx = global_counter[0]
                stem = f"{subject}_{idx:03d}"
                tdir = tier1_dir if s["tier"] == 1 else tier2_dir
                if s["tier"] == 2 and args.mode != "relaxed":
                    continue

                # crop-to-target: compute clamped, evenized crop window
                crop_xywh: Optional[Tuple[int, int, int, int]] = None
                crop_meta: Optional[Dict] = None
                if args.crop_to_target and s.get("target_union_bbox") is not None and src_w > 0 and src_h > 0:
                    ub = s["target_union_bbox"]
                    x1, y1, x2, y2 = float(ub[0]), float(ub[1]), float(ub[2]), float(ub[3])
                    bw = x2 - x1
                    bh = y2 - y1
                    mx = bw * (args.crop_margin / 100.0)
                    my = bh * (args.crop_margin / 100.0)
                    cx1 = max(0.0, x1 - mx)
                    cy1 = max(0.0, y1 - my)
                    cx2 = min(float(src_w), x2 + mx)
                    cy2 = min(float(src_h), y2 + my)
                    cw = evenize(int(cx2 - cx1))
                    ch = evenize(int(cy2 - cy1))
                    cx = evenize(int(cx1))
                    cy = evenize(int(cy1))
                    if cw < args.crop_min_dim or ch < args.crop_min_dim:
                        print(f"  [crop-skip] {stem} target too small "
                              f"({cw}x{ch} < {args.crop_min_dim}); falling back to full frame")
                        n_crops_skipped_small += 1
                    else:
                        crop_xywh = (cx, cy, cw, ch)
                        crop_meta = {"x": cx, "y": cy, "w": cw, "h": ch,
                                     "source_w": src_w, "source_h": src_h,
                                     "margin_pct": args.crop_margin}
                        n_crops_applied += 1

                out_video = tdir / f"{stem}.mp4"
                if not extract_clip(ffmpeg, vid, s["start_sec"], s["end_sec"],
                                    out_video, args.fps_target,
                                    crop_xywh=crop_xywh):
                    global_counter[0] -= 1
                    if crop_xywh is not None:
                        n_crops_applied -= 1
                    print(f"[ffmpeg-fail] {stem} at {s['start_sec']:.2f}s")
                    continue
                (tdir / f"{stem}.txt").write_text(subject, encoding="utf-8")
                meta = {
                    "subject": subject,
                    "tier": s["tier"],
                    "source": str(vid),
                    "start_sec": round(s["start_sec"], 3),
                    "end_sec": round(s["end_sec"], 3),
                    "duration_sec": round(s["end_sec"] - s["start_sec"], 3),
                    "labels": dict(s["labels"]),
                    "sim_max": round(s["sim_max"], 4),
                    "sim_mean": round(s["sim_mean"], 4),
                    "mode": args.mode,
                    "sample_fps": args.sample_fps,
                    "match_threshold": args.match_threshold,
                    "max_other_person_area": args.max_other_person_area,
                    "reject_overlap": args.reject_overlap,
                    "crop": crop_meta,
                }
                (tdir / f"{stem}.json").write_text(json.dumps(meta, indent=2),
                                                   encoding="utf-8")
                crop_str = (f"  crop=({crop_xywh[0]},{crop_xywh[1]},"
                            f"{crop_xywh[2]}x{crop_xywh[3]})"
                            if crop_xywh else "")
                print(f"  kept tier{s['tier']} {stem}  "
                      f"[{s['start_sec']:.1f}-{s['end_sec']:.1f}s]  "
                      f"sim_max={s['sim_max']:.3f}{crop_str}")

            per_video_stats.append({
                "source": str(vid),
                "frames_analyzed": n_total,
                "solo_strict_frames": n_solo_strict,
                "solo_relaxed_frames": n_solo_relaxed,
                "tier1_spans": sum(1 for s in spans if s["tier"] == 1),
                "tier2_spans": sum(1 for s in spans if s["tier"] == 2),
            })
            # strip per-frame from spans before saving
            for s in spans:
                s.pop("frames", None)
                s.pop("target_bboxes", None)
                # convert union bbox to list for JSON serializability
                if s.get("target_union_bbox") is not None:
                    s["target_union_bbox"] = [round(float(v), 1) for v in s["target_union_bbox"]]
                s["labels"] = dict(s["labels"])
            all_spans.extend(spans)
        finally:
            cap.release()

    summary = {
        "subject": subject,
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "references_dir": str(references_dir),
        "mode": args.mode,
        "sample_fps": args.sample_fps,
        "min_span_sec": args.min_span_sec,
        "max_gap_sec": args.max_gap_sec,
        "match_threshold": args.match_threshold,
        "min_face_size": args.min_face_size,
        "max_other_person_area": args.max_other_person_area,
        "reject_overlap": args.reject_overlap,
        "crop_to_target": args.crop_to_target,
        "crop_margin_pct": args.crop_margin,
        "crop_min_dim": args.crop_min_dim,
        "fps_target": args.fps_target,
        "videos_processed": len(videos),
        "total_clips_kept": global_counter[0],
        "tier1_count": sum(1 for s in all_spans if s["tier"] == 1),
        "tier2_count": sum(1 for s in all_spans if s["tier"] == 2),
        "crops_applied": n_crops_applied,
        "crops_skipped_too_small": n_crops_skipped_small,
        "per_video": per_video_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (output_dir / "_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== PHASE 2 DONE ===")
    print(f"total clips: {global_counter[0]}")
    print(f"  tier1: {summary['tier1_count']}  ->  {tier1_dir}")
    if args.mode == "relaxed":
        print(f"  tier2: {summary['tier2_count']}  ->  {tier2_dir}")
    if args.crop_to_target:
        print(f"  crops applied: {n_crops_applied}  "
              f"skipped (too small): {n_crops_skipped_small}")
    if args.reject_overlap:
        print(f"  reject_overlap: ON (frames with target+co-star bbox overlap "
              f"dropped to NOT_SOLO)")
    print(f"elapsed: {summary['elapsed_sec']}s")
    print(f"summary -> {output_dir / '_summary.json'}")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LoRA Data Prep v0.0.2 — two-phase pipeline: bootstrap face "
                    "reference set from source, then detect SOLO target spans."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # --- faces subcommand
    pf = sub.add_parser(
        "faces",
        help="Phase 1: extract clustered face crops from source videos.",
        description="Sample source videos, detect faces (InsightFace), "
                    "cluster-dedupe by embedding similarity (DBSCAN cosine), "
                    "save top-N distinct face crops. User then manually deletes "
                    "all non-target faces before running `spans`.",
    )
    pf.add_argument("--source", required=True, type=Path,
                    help="Folder of source videos (mp4/mkv/avi/mov/webm/wmv).")
    pf.add_argument("--output", required=True, type=Path,
                    help="Folder where face_NNN.png crops are written.")
    pf.add_argument("--count", type=int, default=100,
                    help="Total budget of face crops to save (default 100).")
    pf.add_argument("--per-video-cap", type=int, default=None,
                    help="Max face candidates per source video before clustering. "
                         "Default = ceil(count * 5 / n_videos).")
    pf.add_argument("--sample-rate", type=float, default=2.0,
                    help="Frames sampled per second of source (default 2.0).")
    pf.add_argument("--min-face-size", type=int, default=80,
                    help="Min face bbox edge in px (default 80).")
    pf.add_argument("--no-cluster", action="store_true",
                    help="Disable DBSCAN clustering; round-robin source-diverse "
                         "sample instead. Default is to cluster.")
    pf.set_defaults(func=cmd_faces)

    # --- spans subcommand
    ps = sub.add_parser(
        "spans",
        help="Phase 2: detect SOLO target spans + ffmpeg extract.",
        description="Per sampled frame: YOLO person detection + InsightFace "
                    "match vs the references folder (= manually-culled faces). "
                    "Run-length encode SOLO target frames into spans, route "
                    "tier1/tier2, extract via ffmpeg with caption + metadata.",
    )
    ps.add_argument("--source", required=True, type=Path,
                    help="Folder of source videos.")
    ps.add_argument("--output", required=True, type=Path,
                    help="Folder that will hold tier1/ and (in relaxed mode) tier2/.")
    ps.add_argument("--references", required=True, type=Path,
                    help="Folder of (manually-culled) target face crops; used to "
                         "build a single averaged reference embedding.")
    ps.add_argument("--subject", required=True, type=str,
                    help="Subject name for filename prefix + caption stub.")
    ps.add_argument("--mode", choices=["strict", "relaxed"], default="strict",
                    help="strict = exactly 1 person in frame AND target. "
                         "relaxed = also allow extra persons whose total bbox "
                         "area < --max-other-person-area (writes to tier2/). "
                         "Default strict.")
    ps.add_argument("--sample-fps", type=float, default=4.0,
                    help="Frames per second of source to analyze (default 4.0). "
                         "Higher = finer span boundaries, slower.")
    ps.add_argument("--min-span-sec", type=float, default=2.0,
                    help="Drop spans shorter than this (default 2.0).")
    ps.add_argument("--max-gap-sec", type=float, default=0.5,
                    help="Tolerated NOT_SOLO gap inside a span (default 0.5).")
    ps.add_argument("--match-threshold", type=float, default=0.4,
                    help="Min InsightFace cosine similarity (default 0.4).")
    ps.add_argument("--min-face-size", type=int, default=80,
                    help="Min face bbox edge in px (default 80).")
    ps.add_argument("--max-other-person-area", type=float, default=0.15,
                    help="Relaxed mode: max fraction of frame area occupied by "
                         "non-target persons. Default 0.15.")
    ps.add_argument("--reject-overlap", action="store_true",
                    help="Relaxed mode only: drop frames where target's person "
                         "bbox overlaps any other person's bbox (IoU > 0). Treats "
                         "'bodies touching' as unsalvageable. Default off.")
    ps.add_argument("--crop-to-target", action="store_true",
                    help="After span detection, crop each output clip to the "
                         "union of target person bboxes across the span (with "
                         "--crop-margin). Drops co-stars who are in a different "
                         "spatial region of the frame; preserves natural "
                         "background. Default off.")
    ps.add_argument("--crop-margin", type=float, default=20.0,
                    help="Crop mode: percentage of bbox dimensions added as "
                         "margin around the target union bbox. Default 20.0.")
    ps.add_argument("--crop-min-dim", type=int, default=256,
                    help="Crop mode: if cropped width or height would be below "
                         "this (px), skip crop for that span (fall back to full "
                         "frame). Default 256.")
    ps.add_argument("--fps-target", type=int, default=24,
                    help="Output mp4 fps (default 24).")
    ps.set_defaults(func=cmd_spans)

    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as e:
        print(f"[fatal] {e}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
