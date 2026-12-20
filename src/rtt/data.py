"""Download SportsMOT and build a YOLO-format view of it.

SportsMOT is in MOT17 format: <split>/<seq>/img1/000001.jpg, gt/gt.txt, seqinfo.ini.
gt.txt rows: frame, track_id, x, y, w, h, conf, class, visibility (pixels, 1-based frames).
Only players on the court/pitch are annotated: referees, coaches and spectators are not.

The YOLO view uses hard links, so it costs no extra disk and needs no admin rights on Windows:
  data/yolo/images/<split>/<seq>_<frame>.jpg  ->  data/sportsmot/<split>/<seq>/img1/<frame>.jpg
  data/yolo/labels/<split>/<seq>_<frame>.txt     one line per player: 0 cx cy w h (normalized)

Usage:
  uv run rtt-data download              # train + val tars (~13 GB), skips the 23 GB unlabeled test split
  uv run rtt-data convert               # train every 3rd frame, val every 10th frame
"""

import argparse
import configparser
import os
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path

from rtt import DATA, RAW, YOLO

REPO_ID = "MCG-NJU/SportsMOT"
SPLITS = ("train", "val")


def download(splits: tuple[str, ...]) -> None:
    from huggingface_hub import hf_hub_download

    tars = DATA / "tars"
    RAW.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test", "basketball", "football", "volleyball"):
        src = hf_hub_download(REPO_ID, f"splits_txt/{name}.txt", repo_type="dataset", local_dir=tars)
        shutil.copy(src, RAW / f"{name}.txt")
    for split in splits:
        if (RAW / split).is_dir():
            print(f"{split}: already extracted, skipping")
            continue
        print(f"{split}: downloading (several GB, resumable)...")
        tar_path = hf_hub_download(REPO_ID, f"dataset/{split}.tar", repo_type="dataset", local_dir=tars)
        print(f"{split}: extracting...")
        with tarfile.open(tar_path) as tar:
            # filter="data" rejects absolute paths, '..' and links that escape RAW (untrusted archive).
            tar.extractall(RAW, filter="data")
        # Some releases nest the split inside an extra folder; normalise to RAW/<split>/<seq>.
        if not (RAW / split).is_dir():
            found = next(RAW.rglob(split), None)
            if found is None or not found.is_dir():
                raise RuntimeError(f"could not find '{split}' folder after extracting {tar_path}")
            found.rename(RAW / split)
    print(f"done; tars kept in {tars} (delete them to reclaim ~13 GB)")


def read_seqinfo(seq_dir: Path) -> dict[str, str]:
    ini = configparser.ConfigParser()
    ini.read(seq_dir / "seqinfo.ini")
    return dict(ini["Sequence"])


def convert_split(split: str, stride: int) -> tuple[int, int]:
    img_out = YOLO / "images" / split
    lbl_out = YOLO / "labels" / split
    for d in (img_out, lbl_out):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    n_images = n_boxes = 0
    for seq_dir in sorted(p for p in (RAW / split).iterdir() if p.is_dir()):
        info = read_seqinfo(seq_dir)
        w, h = float(info["imwidth"]), float(info["imheight"])
        ext = info.get("imext", ".jpg")
        length = int(info["seqlength"])

        boxes: dict[int, list[str]] = defaultdict(list)
        for line in (seq_dir / "gt" / "gt.txt").read_text().splitlines():
            f, _tid, x, y, bw, bh, *_ = line.split(",")
            x, y, bw, bh = float(x), float(y), float(bw), float(bh)
            # Clip to the image: annotators extend occluded players past the border.
            x0, y0 = max(x, 0.0), max(y, 0.0)
            x1, y1 = min(x + bw, w), min(y + bh, h)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
            boxes[int(f)].append(f"0 {cx:.6f} {cy:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")

        for frame in range(1, length + 1, stride):
            src = seq_dir / "img1" / f"{frame:06d}{ext}"
            if not src.exists():
                continue
            stem = f"{seq_dir.name}_{frame:06d}"
            os.link(src, img_out / f"{stem}{ext}")
            (lbl_out / f"{stem}.txt").write_text("\n".join(boxes.get(frame, [])))
            n_images += 1
            n_boxes += len(boxes.get(frame, []))
    return n_images, n_boxes


def convert(train_stride: int, val_stride: int) -> None:
    for split, stride in (("train", train_stride), ("val", val_stride)):
        n_img, n_box = convert_split(split, stride)
        print(f"{split}: {n_img} images, {n_box} boxes (every {stride} frame(s))")
    yaml = YOLO / "sportsmot.yaml"
    yaml.write_text(
        f"path: {YOLO.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: player\n"
    )
    print(f"wrote {yaml}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--splits", nargs="+", default=list(SPLITS), choices=["train", "val", "test"])
    c = sub.add_parser("convert")
    c.add_argument("--train-stride", type=int, default=3, help="keep every Nth train frame")
    c.add_argument("--val-stride", type=int, default=10, help="keep every Nth val frame (detection mAP only)")
    args = p.parse_args()
    if args.cmd == "download":
        download(tuple(args.splits))
    else:
        convert(args.train_stride, args.val_stride)


if __name__ == "__main__":
    main()
