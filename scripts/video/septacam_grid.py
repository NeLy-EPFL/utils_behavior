#!/usr/bin/env python3
"""Make a single grid video from the 7 synchronized Septacam cameras.

The rig records 7 videos of one fly:
    cameras 0,1,2  -> left side  (back -> front)
    camera  3      -> front / ball-tracking view
    cameras 4,5,6  -> right side (back -> front)

The grid is laid out so it reads spatially, the way the cameras wrap around
the fly: down the left column (back -> front), across the front/ball view at
the bottom centre, then up the right column (front -> back).

    +--------+--------+--------+
    |  cam0  |        |  cam6  |   <- back
    +--------+--------+--------+
    |  cam1  |  cam3  |  cam5  |   <- front/ball in centre
    +--------+--------+--------+
    |  cam2  |        |  cam4  |   <- front
    +--------+--------+--------+

The two empty centre cells are left black. Assembly is done entirely with
ffmpeg (xstack + drawtext), mirroring the backend used by the nickname-grid
script so no OpenCV/CUDA is required. NVENC encode is available via --gpu.
"""

import argparse
import logging
import subprocess
import threading
from pathlib import Path

from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("septacam_grid")

# --- Layout ----------------------------------------------------------------
# camera index -> (col, row, label) in a 3x3 grid. (0,0) is top-left.
# Left column reads back->front going down; right column front->back going up;
# the front/ball camera sits in the centre cell (black above and below it).
LAYOUT = {
    0: (0, 0, "0 · left-back"),
    1: (0, 1, "1 · left-mid"),
    2: (0, 2, "2 · left-front"),
    3: (1, 1, "3 · front/ball"),
    4: (2, 2, "4 · right-front"),
    5: (2, 1, "5 · right-mid"),
    6: (2, 0, "6 · right-back"),
}
N_CAMERAS = 7


# --- ffprobe helpers --------------------------------------------------------
def get_video_info(path: Path):
    """Return (width, height, fps, nb_frames) for a video, or None on error."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames",
            "-of",
            "csv=p=0",
            str(path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode != 0:
        return None
    try:
        w, h, rate, nb = result.stdout.strip().split(",")
        num, den = rate.split("/")
        fps = float(num) / float(den) if float(den) else float(num)
        nb_frames = int(nb) if nb.isdigit() else 0
        return int(w), int(h), fps, nb_frames
    except ValueError:
        return None


# --- progress-aware ffmpeg runner (mirrors make_nickname_grid_cuda) ---------
def run_ffmpeg_with_progress(cmd, total_frames, label=""):
    """Run an ffmpeg command, showing a tqdm bar driven by -progress pipe:1."""
    progress_cmd = list(cmd)
    progress_cmd[-1:] = ["-progress", "pipe:1", "-nostats", progress_cmd[-1]]

    stderr_lines = []
    bar = tqdm(
        total=total_frames if total_frames > 0 else None,
        unit="fr",
        desc=label,
        leave=False,
        dynamic_ncols=True,
    )
    last_frame = 0
    proc = subprocess.Popen(
        progress_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:

        def _drain_stderr():
            for line in proc.stderr:
                stderr_lines.append(line)

        t = threading.Thread(target=_drain_stderr, daemon=True)
        t.start()

        for line in proc.stdout:
            line = line.strip()
            if line.startswith("frame="):
                try:
                    frame = int(line.split("=", 1)[1])
                    bar.update(frame - last_frame)
                    last_frame = frame
                except ValueError:
                    pass

        proc.wait()
        t.join()
    finally:
        bar.close()

    return subprocess.CompletedProcess(
        args=progress_cmd,
        returncode=proc.returncode,
        stdout="",
        stderr="".join(stderr_lines),
    )


def _esc(text: str) -> str:
    """Escape special characters for ffmpeg drawtext."""
    return text.replace("\\", "\\\\").replace("'", "’").replace(":", "\\:")


# --- grid assembly ----------------------------------------------------------
def build_filter_complex(cell_w, cell_h, sep, label_h, title, fontsize):
    """Construct the ffmpeg filter_complex string for the 7-camera grid.

    Inputs are expected in camera order (input i == camera i).
    """
    slot_w = cell_w + sep
    slot_h = cell_h + label_h + sep

    parts = []
    for cam in range(N_CAMERAS):
        col, row, label = LAYOUT[cam]
        # scale -> uniform cell, pad a label strip below, centre the label text
        cell = (
            f"[{cam}:v]scale={cell_w}:{cell_h},setsar=1,"
            f"pad=iw:ih+{label_h}:0:0:black,"
            f"drawtext=text='{_esc(label)}':x=(w-tw)/2:y={cell_h + (label_h - fontsize) // 2}:"
            f"fontsize={fontsize}:fontcolor=white:font=Mono[cell{cam}]"
        )
        parts.append(cell)

    # xstack: place each cell at its (col,row); empty centre cells stay fill=black
    layout = "|".join(
        f"{LAYOUT[cam][0] * slot_w}_{LAYOUT[cam][1] * slot_h}" for cam in range(N_CAMERAS)
    )
    inputs = "".join(f"[cell{cam}]" for cam in range(N_CAMERAS))
    parts.append(
        f"{inputs}xstack=inputs={N_CAMERAS}:layout={layout}:fill=black[grid]"
    )

    if title:
        title_h = max(2, ((fontsize + 14) // 2) * 2)
        parts.append(
            f"[grid]pad=iw:ih+{title_h}:0:{title_h}:black,"
            f"drawtext=text='{_esc(title)}':x=10:y=10:"
            f"fontsize={fontsize + 6}:fontcolor=white:font=Mono[out]"
        )
    else:
        parts.append("[grid]copy[out]")

    return "; ".join(parts)


OUTPUT_NAME = "septacam_grid.mp4"


def has_all_cameras(folder: Path) -> bool:
    """True if the folder contains camera_0.mp4 … camera_6.mp4."""
    return all((folder / f"camera_{cam}.mp4").exists() for cam in range(N_CAMERAS))


def find_camera_dirs(root: Path):
    """Yield every directory under root (inclusive) that holds the 7 cameras."""
    dirs = []
    if has_all_cameras(root):
        dirs.append(root)
    for sub in sorted(root.rglob("*")):
        if sub.is_dir() and has_all_cameras(sub):
            dirs.append(sub)
    return dirs


def resolve_camera_paths(folder: Path):
    """Return the 7 camera_<i>.mp4 paths in index order, erroring if any miss."""
    paths = []
    for cam in range(N_CAMERAS):
        p = folder / f"camera_{cam}.mp4"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        paths.append(p)
    return paths


def default_title(folder: Path) -> str:
    """Build a readable title from the experiment path.

    .../<experiment>/<fly>/<trial>/behData/videos -> "experiment/fly/trial".
    """
    parts = folder.parts
    if "behData" in parts:
        i = parts.index("behData")
        return "/".join(parts[max(0, i - 3) : i])
    return folder.name


def make_grid(
    folder: Path,
    output: Path,
    scale: float = 0.5,
    sep: int = 4,
    crf: int = 23,
    fontsize: int = 16,
    title: str = None,
    use_gpu: bool = False,
    test: bool = False,
    test_duration: float = 5.0,
) -> bool:
    paths = resolve_camera_paths(folder)

    info = get_video_info(paths[0])
    if not info:
        logger.error(f"Cannot read video info from {paths[0]}")
        return False
    src_w, src_h, fps, nb_frames = info

    cell_w = (int(src_w * scale) // 2) * 2
    cell_h = (int(src_h * scale) // 2) * 2
    label_h = ((fontsize + 8) // 2) * 2

    if title is None:
        title = default_title(folder)

    filter_complex = build_filter_complex(
        cell_w, cell_h, sep, label_h, title, fontsize
    )

    cmd = ["ffmpeg"]
    for p in paths:
        if test:
            cmd += ["-t", str(test_duration)]
        cmd += ["-i", str(p)]
    cmd += ["-filter_complex", filter_complex, "-map", "[out]"]

    if use_gpu:
        cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(crf)]
    else:
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf)]
    cmd += ["-pix_fmt", "yuv420p", "-r", str(int(round(fps))), "-an", "-y", str(output)]

    cols = max(LAYOUT[c][0] for c in LAYOUT) + 1
    rows = max(LAYOUT[c][1] for c in LAYOUT) + 1
    logger.info(
        f"Grid {cols}×{rows}, cell {cell_w}×{cell_h} (scale {scale}), "
        f"{fps:.0f} fps -> {output}"
    )

    total_frames = int(test_duration * fps) if test else nb_frames
    result = run_ffmpeg_with_progress(cmd, total_frames=total_frames, label=output.stem)

    if result.returncode != 0:
        logger.error(f"ffmpeg failed:\n{result.stderr[-3000:]}")
        return False

    size_mb = output.stat().st_size / (1024**2)
    logger.info(f"✓ Grid created: {output} ({size_mb:.1f} MB)")
    return True


def parse_args():
    p = argparse.ArgumentParser(
        description="Build a spatial grid video from the 7 Septacam cameras.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "folder",
        type=Path,
        help=(
            "Directory containing camera_0.mp4 … camera_6.mp4, or a parent "
            "directory to scan recursively for such directories (batch mode)"
        ),
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild grids that already exist (default: skip them)",
    )
    p.add_argument(
        "--scale",
        type=float,
        default=0.5,
        help="Per-cell downscale factor relative to source (1.0 = full res)",
    )
    p.add_argument("--sep", type=int, default=4, help="Separator width between cells (px)")
    p.add_argument("--crf", type=int, default=23, help="x264/NVENC quality (lower = better)")
    p.add_argument("--fontsize", type=int, default=16, help="Label font size")
    p.add_argument(
        "--title",
        type=str,
        default=None,
        help="Title bar text (default: derived from path; '' to disable)",
    )
    p.add_argument("--gpu", action="store_true", help="Encode with NVENC (h264_nvenc)")
    p.add_argument(
        "--test",
        action="store_true",
        help="Only process the first --test-duration seconds (quick preview)",
    )
    p.add_argument("--test-duration", type=float, default=5.0, help="Seconds for --test")
    return p.parse_args()


def main():
    args = parse_args()
    root = args.folder
    if not root.is_dir():
        logger.error(f"Not a directory: {root}")
        raise SystemExit(1)

    camera_dirs = find_camera_dirs(root)
    if not camera_dirs:
        logger.error(f"No directory with camera_0…6.mp4 found under {root}")
        raise SystemExit(1)

    pending = []
    skipped = 0
    for folder in camera_dirs:
        output = folder / OUTPUT_NAME
        if output.exists() and not args.overwrite:
            logger.info(f"Skipping (grid exists): {output}")
            skipped += 1
            continue
        pending.append((folder, output))

    logger.info(
        f"Found {len(camera_dirs)} camera directories — "
        f"{len(pending)} to build, {skipped} skipped"
    )

    failures = []
    for i, (folder, output) in enumerate(pending, 1):
        logger.info(f"[{i}/{len(pending)}] {folder}")
        ok = make_grid(
            folder=folder,
            output=output,
            scale=args.scale,
            sep=args.sep,
            crf=args.crf,
            fontsize=args.fontsize,
            title=args.title,
            use_gpu=args.gpu,
            test=args.test,
            test_duration=args.test_duration,
        )
        if not ok:
            failures.append(folder)

    if failures:
        logger.error(f"{len(failures)} grid(s) failed:")
        for f in failures:
            logger.error(f"  {f}")
        raise SystemExit(1)
    raise SystemExit(0)


if __name__ == "__main__":
    main()
