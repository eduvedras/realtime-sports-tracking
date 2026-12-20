"""Turn SportsMOT val image sequences into H.264 videos, the input a live pipeline actually receives.

SportsMOT ships JPEG frames. A broadcast pipeline receives a compressed video stream, and decoding
it is part of the per-frame cost, so the benchmark runs on MP4s: H.264, 25 fps, no B-frames
(no reordering delay), CRF 18 (visually lossless) - roughly a contribution-feed profile.

Usage:
  uv run rtt-videos                 # all val sequences -> data/videos/val/<seq>.mp4, plus the benchmark clip
  uv run rtt-videos --bench-only    # only data/videos/bench.mp4

The benchmark clip joins the first val sequence of each sport (basketball, football, volleyball), so the
numbers mix crowded and sparse scenes, about 2,150 frames at 1280x720.
"""

import argparse
import subprocess
from pathlib import Path

from rtt import DATA, ROOT
from rtt.evaluate import val_sequences

FFMPEG = ROOT / "third_party" / "ffmpeg" / "bin" / "ffmpeg.exe"


def make_video(seq: Path, out: Path, crf: int) -> None:
    cmd = [
        str(FFMPEG), "-y", "-loglevel", "error", "-framerate", "25", "-i", str(seq / "img1" / "%06d.jpg"),
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-bf", "0", "-g", "50", "-pix_fmt", "yuv420p",
        str(out),
    ]
    subprocess.run(cmd, check=True)


SPORTS = ("basketball", "football", "volleyball")


def bench_sequences() -> list[Path]:
    val = {s.name: s for s in val_sequences()}
    picks = []
    for sport in SPORTS:
        names = (DATA / "sportsmot" / f"{sport}.txt").read_text().split()
        picks.append(next(val[n] for n in names if n in val))
    return picks


def make_bench(out_dir: Path, crf: int) -> Path:
    parts = []
    for seq in bench_sequences():
        part = out_dir / "val" / f"{seq.name}.mp4"
        if not part.exists():
            make_video(seq, part, crf)
        parts.append(part)
    lst = out_dir / "bench_list.txt"
    lst.write_text("".join(f"file '{q.as_posix()}'\n" for q in parts))
    out = out_dir / "bench.mp4"
    # Same encoder settings for every part, so the streams can be joined without re-encoding.
    subprocess.run([str(FFMPEG), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(out)], check=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--bench-only", action="store_true")
    args = p.parse_args()
    root = DATA / "videos"
    out_dir = root / "val"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(make_bench(root, args.crf))
    if args.bench_only:
        return
    for seq in val_sequences():
        out = out_dir / f"{seq.name}.mp4"
        if not out.exists():
            make_video(seq, out, args.crf)
        print(out)


if __name__ == "__main__":
    main()
