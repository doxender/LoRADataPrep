"""
extract_clips.py - LoRA Data Prep CLI core.

Pipeline:
  source video -> PySceneDetect shot boundaries
                -> 3-sec candidate slicing within each shot
                -> OpenCV Laplacian-variance sharpness filter (5 frames per candidate)
                -> InsightFace identity match vs reference set (or face-presence fallback)
                -> ffmpeg cut to <subject>_NNN.mp4 + .txt caption + .json metadata
  -> _summary.json with overall stats

See README.md / CONTEXT.md for full documentation.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

import cv2  # type: ignore
import numpy as np  # type: ignore


VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

HARDCODED_FFMPEG_FALLBACK = (
    r"C:/Users/danox/Documents/ComfyUI/.venv/Lib/site-packages/"
    r"imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe"
)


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


def sample_frames(cap: cv2.VideoCapture, start_sec: float, end_sec: float,
                  n: int = 5) -> List[np.ndarray]:
    """Sample n evenly-spaced frames from [start_sec, end_sec)."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    duration = max(end_sec - start_sec, 0.001)
    timestamps = [start_sec + duration * (i + 0.5) / n for i in range(n)]
    frames: List[np.ndarray] = []
    for t in timestamps:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    return frames


# --------------------------------------------------------------------------- #
# Identity / face matching
# --------------------------------------------------------------------------- #

class IdentityMatcher:
    """InsightFace-backed identity matcher.

    If reference folder is provided, computes an averaged reference embedding
    and exposes score_frames() to score candidate frames against it.

    If reference folder is None/empty, falls back to face-presence-only mode
    via OpenCV Haar cascade.
    """

    def __init__(self, reference_folder: Optional[Path],
                 min_face_size: int = 80):
        self.min_face_size = min_face_size
        self.reference_embedding: Optional[np.ndarray] = None
        self._insight_app = None
        self._haar = None
        self._mode = "haar"  # or "insight"

        if reference_folder and reference_folder.exists():
            refs = sorted([
                p for p in reference_folder.iterdir()
                if p.suffix.lower() in IMAGE_EXTS
            ])
            if refs:
                self._init_insightface()
                emb = self._build_reference_embedding(refs)
                if emb is not None:
                    self.reference_embedding = emb
                    self._mode = "insight"
                    print(f"[identity] InsightFace mode: averaged embedding "
                          f"from {len(refs)} reference images")
                    return

        # fallback
        self._init_haar()
        print("[identity] Face-presence-only fallback (OpenCV Haar)")

    def _init_insightface(self) -> None:
        if self._insight_app is not None:
            return
        from insightface.app import FaceAnalysis  # type: ignore

        # CPU provider by default; v0.0.2 swaps to CUDA when onnxruntime-gpu lands.
        self._insight_app = FaceAnalysis(
            name="buffalo_l", providers=["CPUExecutionProvider"]
        )
        self._insight_app.prepare(ctx_id=-1, det_size=(640, 640))

    def _init_haar(self) -> None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._haar = cv2.CascadeClassifier(str(cascade_path))

    def _build_reference_embedding(self, refs: List[Path]) -> Optional[np.ndarray]:
        embs: List[np.ndarray] = []
        for p in refs:
            img = cv2.imread(str(p))
            if img is None:
                continue
            faces = self._insight_app.get(img)
            if not faces:
                continue
            # pick largest face by bbox area
            faces.sort(
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                reverse=True,
            )
            embs.append(faces[0].normed_embedding)
        if not embs:
            return None
        avg = np.mean(np.stack(embs, axis=0), axis=0)
        # re-normalize
        norm = np.linalg.norm(avg) + 1e-9
        return avg / norm

    def score_frames(self, frames: List[np.ndarray]) -> Tuple[float, int]:
        """Return (max_similarity_or_zero, frames_with_face).

        In InsightFace mode, max_similarity is across all detected faces in
        all frames. In Haar mode, max_similarity is always 0.0 (not meaningful)
        and the caller relies on frames_with_face only.
        """
        if self._mode == "insight":
            assert self.reference_embedding is not None
            max_sim = 0.0
            with_face = 0
            for frame in frames:
                faces = self._insight_app.get(frame)
                if not faces:
                    continue
                with_face += 1
                for f in faces:
                    w = f.bbox[2] - f.bbox[0]
                    h = f.bbox[3] - f.bbox[1]
                    if min(w, h) < self.min_face_size:
                        continue
                    sim = float(np.dot(f.normed_embedding, self.reference_embedding))
                    if sim > max_sim:
                        max_sim = sim
            return max_sim, with_face

        # Haar fallback
        with_face = 0
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._haar.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5,
                minSize=(self.min_face_size, self.min_face_size),
            )
            if len(faces) > 0:
                with_face += 1
        return 0.0, with_face

    @property
    def mode(self) -> str:
        return self._mode


# --------------------------------------------------------------------------- #
# Scene detection
# --------------------------------------------------------------------------- #

def detect_shots(video_path: Path) -> List[Tuple[float, float]]:
    """Return list of (start_sec, end_sec) shot ranges."""
    from scenedetect import detect, ContentDetector  # type: ignore

    scenes = detect(str(video_path), ContentDetector())
    return [(s.get_seconds(), e.get_seconds()) for s, e in scenes]


# --------------------------------------------------------------------------- #
# ffmpeg clip extraction
# --------------------------------------------------------------------------- #

def extract_clip(ffmpeg: str, source: Path, start_sec: float, end_sec: float,
                 out_path: Path, fps: int) -> bool:
    duration = end_sec - start_sec
    cmd = [
        ffmpeg, "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", str(source),
        "-t", f"{duration:.3f}",
        "-an",
        "-r", str(fps),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        str(out_path),
    ]
    try:
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False
        )
        return result.returncode == 0 and out_path.exists()
    except Exception as e:
        print(f"[ffmpeg] error on {out_path.name}: {e}")
        return False


# --------------------------------------------------------------------------- #
# Per-video processing
# --------------------------------------------------------------------------- #

def process_video(video_path: Path, output_dir: Path, subject: str,
                  matcher: IdentityMatcher, ffmpeg: str,
                  clip_duration: float, min_scene: float,
                  max_clips: int, min_sharpness: float,
                  match_threshold: float, fps_target: int,
                  global_counter: List[int]) -> dict:
    """Process a single source video. Returns stats dict."""
    print(f"\n=== {video_path.name} ===")
    stats = {
        "source": str(video_path),
        "kept": 0,
        "dropped_too_short": 0,
        "dropped_blurry": 0,
        "dropped_no_face": 0,
        "dropped_low_match": 0,
        "dropped_ffmpeg": 0,
        "shots": 0,
    }
    try:
        shots = detect_shots(video_path)
    except Exception as e:
        print(f"[scenedetect] error: {e}")
        stats["error"] = str(e)
        return stats

    stats["shots"] = len(shots)
    print(f"[scenedetect] {len(shots)} shots")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[opencv] failed to open {video_path}")
        stats["error"] = "opencv_open_failed"
        return stats

    kept_for_this_video = 0
    try:
        for shot_idx, (shot_start, shot_end) in enumerate(shots):
            shot_len = shot_end - shot_start
            if shot_len < min_scene:
                continue

            n_candidates = int(shot_len // clip_duration)
            if n_candidates <= 0:
                stats["dropped_too_short"] += 1
                continue

            for k in range(n_candidates):
                if kept_for_this_video >= max_clips:
                    break

                cand_start = shot_start + k * clip_duration
                cand_end = cand_start + clip_duration

                frames = sample_frames(cap, cand_start, cand_end, n=5)
                if not frames:
                    stats["dropped_too_short"] += 1
                    continue

                sharpness = float(np.mean([laplacian_variance(f) for f in frames]))
                if sharpness < min_sharpness:
                    stats["dropped_blurry"] += 1
                    continue

                max_sim, with_face = matcher.score_frames(frames)

                if matcher.mode == "insight":
                    if max_sim < match_threshold:
                        stats["dropped_low_match"] += 1
                        continue
                else:
                    # Haar: need >=2 of 5 frames to have any face
                    if with_face < 2:
                        stats["dropped_no_face"] += 1
                        continue

                global_counter[0] += 1
                idx = global_counter[0]
                stem = f"{subject}_{idx:03d}"
                clip_path = output_dir / f"{stem}.mp4"
                if not extract_clip(ffmpeg, video_path, cand_start, cand_end,
                                    clip_path, fps_target):
                    stats["dropped_ffmpeg"] += 1
                    global_counter[0] -= 1  # roll back; no clip written
                    continue

                # caption stub
                (output_dir / f"{stem}.txt").write_text(subject, encoding="utf-8")

                # metadata sidecar
                meta = {
                    "source": str(video_path),
                    "start_sec": round(cand_start, 3),
                    "end_sec": round(cand_end, 3),
                    "duration_sec": round(clip_duration, 3),
                    "sharpness_mean": round(sharpness, 2),
                    "face_match_score": round(max_sim, 4) if matcher.mode == "insight" else None,
                    "frames_with_face": with_face,
                    "shot_idx": shot_idx,
                    "subject": subject,
                    "matcher_mode": matcher.mode,
                }
                (output_dir / f"{stem}.json").write_text(
                    json.dumps(meta, indent=2), encoding="utf-8"
                )
                kept_for_this_video += 1
                stats["kept"] += 1
                score_str = f"match={max_sim:.3f}" if matcher.mode == "insight" else f"faces={with_face}"
                print(f"  kept {stem}  (sharp={sharpness:.1f}, {score_str}, shot={shot_idx})")

            if kept_for_this_video >= max_clips:
                print(f"  cap reached ({max_clips})")
                break
    finally:
        cap.release()

    print(f"[{video_path.name}] kept={stats['kept']} "
          f"blurry={stats['dropped_blurry']} "
          f"no_face={stats['dropped_no_face']} "
          f"low_match={stats['dropped_low_match']} "
          f"ffmpeg_fail={stats['dropped_ffmpeg']}")
    return stats


# --------------------------------------------------------------------------- #
# CLI entrypoint
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cut long source videos into Wan 2.2 LoRA training-ready snippets."
    )
    p.add_argument("--source", required=True, type=Path,
                   help="Folder of source videos (mp4/mkv/avi/mov/webm/wmv).")
    p.add_argument("--output", required=True, type=Path,
                   help="Folder for extracted clips + sidecars.")
    p.add_argument("--subject", required=True, type=str,
                   help="Subject name; used as filename prefix + caption stub.")
    p.add_argument("--references", type=Path, default=None,
                   help="Folder of reference images for InsightFace identity match. "
                        "If omitted, falls back to face-presence-only.")
    p.add_argument("--clip-duration", type=float, default=3.0,
                   help="Seconds per snippet (default 3.0).")
    p.add_argument("--min-scene", type=float, default=2.0,
                   help="Minimum shot length to consider (default 2.0).")
    p.add_argument("--max-clips", type=int, default=30,
                   help="Max clips kept per source video (default 30).")
    p.add_argument("--min-sharpness", type=float, default=50.0,
                   help="Min mean Laplacian variance to keep (default 50.0).")
    p.add_argument("--min-face-size", type=int, default=80,
                   help="Min face bbox edge in px (default 80).")
    p.add_argument("--match-threshold", type=float, default=0.4,
                   help="Min cosine similarity to reference embedding (default 0.4).")
    p.add_argument("--fps-target", type=int, default=24,
                   help="Output fps (default 24).")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    source_dir: Path = args.source
    output_dir: Path = args.output
    subject: str = args.subject

    if not source_dir.exists():
        print(f"[error] source folder not found: {source_dir}", file=sys.stderr)
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted([
        p for p in source_dir.iterdir()
        if p.suffix.lower() in VIDEO_EXTS
    ])
    if not videos:
        print(f"[error] no videos in {source_dir} (extensions: {sorted(VIDEO_EXTS)})",
              file=sys.stderr)
        return 2

    print(f"[setup] source: {source_dir}")
    print(f"[setup] output: {output_dir}")
    print(f"[setup] subject: {subject}")
    print(f"[setup] {len(videos)} source video(s)")

    try:
        ffmpeg = find_ffmpeg()
    except RuntimeError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 3
    print(f"[setup] ffmpeg: {ffmpeg}")

    matcher = IdentityMatcher(
        reference_folder=args.references,
        min_face_size=args.min_face_size,
    )

    global_counter = [0]
    all_stats: List[dict] = []
    for vid in videos:
        try:
            stats = process_video(
                video_path=vid,
                output_dir=output_dir,
                subject=subject,
                matcher=matcher,
                ffmpeg=ffmpeg,
                clip_duration=args.clip_duration,
                min_scene=args.min_scene,
                max_clips=args.max_clips,
                min_sharpness=args.min_sharpness,
                match_threshold=args.match_threshold,
                fps_target=args.fps_target,
                global_counter=global_counter,
            )
            all_stats.append(stats)
        except Exception as e:
            print(f"[error] {vid.name}: {e}")
            traceback.print_exc()
            all_stats.append({"source": str(vid), "error": str(e)})

    # roll-up
    totals: Counter = Counter()
    for s in all_stats:
        for k, v in s.items():
            if isinstance(v, int):
                totals[k] += v

    summary = {
        "subject": subject,
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "matcher_mode": matcher.mode,
        "match_threshold": args.match_threshold if matcher.mode == "insight" else None,
        "min_sharpness": args.min_sharpness,
        "clip_duration_sec": args.clip_duration,
        "fps_target": args.fps_target,
        "videos_processed": len(videos),
        "total_kept": totals["kept"],
        "totals": dict(totals),
        "per_video": all_stats,
    }
    (output_dir / "_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== SUMMARY ===")
    print(f"videos:       {len(videos)}")
    print(f"total kept:   {totals['kept']}")
    print(f"blurry:       {totals['dropped_blurry']}")
    print(f"no face:      {totals['dropped_no_face']}")
    print(f"low match:    {totals['dropped_low_match']}")
    print(f"ffmpeg fail:  {totals['dropped_ffmpeg']}")
    print(f"summary -> {output_dir / '_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
