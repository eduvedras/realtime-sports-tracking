"""Evaluation: one code path scores every detector variant and every tracker.

The C++ pipeline and the PyTorch reference both write MOTChallenge-style text files, and everything
is scored here, so PyTorch, TensorRT FP32/FP16/INT8 and the trackers are compared like for like.

  det file:   frame, -1, x, y, w, h, score, -1, -1, -1     (1-based frames, pixels)
  track file: frame, id, x, y, w, h, score, -1, -1, -1

Subcommands:
  pytorch-dets  --out-dir DIR [--stride 10]   Ultralytics predictions on SportsMOT val -> det files
  map           --dets-dir DIR [--stride 10]   mAP50 / mAP50-95 against val ground truth
  track-ref     --dets-dir DIR --out-dir DIR   Ultralytics BYTETracker on det files -> track files
  hota          --tracks-dir DIR               TrackEval HOTA / MOTA / IDF1 on SportsMOT val
  compare       --a DIR --b DIR                frame-by-frame agreement of two trackers' outputs
"""

import argparse
import configparser
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rtt import RAW, RESULTS

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def val_sequences() -> list[Path]:
    return sorted(p for p in (RAW / "val").iterdir() if p.is_dir())


def seq_length(seq: Path) -> int:
    ini = configparser.ConfigParser()
    ini.read(seq / "seqinfo.ini")
    return int(ini["Sequence"]["seqLength"])


def read_mot(path: Path) -> dict[int, np.ndarray]:
    """frame -> array of rows [id, x1, y1, x2, y2, score]."""
    out: dict[int, list] = defaultdict(list)
    if path.exists():
        for line in path.read_text().splitlines():
            v = line.split(",")
            if len(v) < 7:
                continue
            f, i, x, y, w, h, s = int(float(v[0])), int(float(v[1])), *map(float, v[2:7])
            out[f].append([i, x, y, x + w, y + h, s])
    return {f: np.asarray(r, dtype=np.float64) for f, r in out.items()}


def gt_boxes(seq: Path) -> dict[int, np.ndarray]:
    """Ground truth as xyxy, clipped to the frame exactly like the YOLO training labels."""
    ini = configparser.ConfigParser()
    ini.read(seq / "seqinfo.ini")
    w, h = float(ini["Sequence"]["imWidth"]), float(ini["Sequence"]["imHeight"])
    out = {}
    for f, rows in read_mot(seq / "gt" / "gt.txt").items():
        b = rows[:, 1:5].copy()
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
        keep = ((b[:, 2] - b[:, 0]) >= 2) & ((b[:, 3] - b[:, 1]) >= 2)
        out[f] = b[keep]
    return out


# ------------------------------------------------------------------------------------------- PyTorch


def pytorch_dets(weights: Path, out_dir: Path, stride: int, imgsz=(736, 1280)) -> None:
    from ultralytics import YOLO as Model

    model = Model(str(weights))
    out_dir.mkdir(parents=True, exist_ok=True)
    for seq in val_sequences():
        lines = []
        for frame in range(1, seq_length(seq) + 1, stride):
            img = seq / "img1" / f"{frame:06d}.jpg"
            # nms=False: the NMS-free head, as in the exported engine (Ultralytics defaults to head + NMS)
            r = model.predict(str(img), imgsz=imgsz, conf=0.001, max_det=300, nms=False, verbose=False)[0]
            for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                lines.append(f"{frame},-1,{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{s:.5f},-1,-1,-1")
        (out_dir / f"{seq.name}.txt").write_text("\n".join(lines) + "\n")
        print(f"{seq.name}: {len(lines)} boxes")


# ----------------------------------------------------------------------------------------------- mAP


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-7)


def match(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """True-positive matrix [n_pred, 10]: greedy by IoU per threshold (as Ultralytics' validator)."""
    tp = np.zeros((len(pred), len(IOU_THRESHOLDS)), dtype=bool)
    if len(pred) == 0 or len(gt) == 0:
        return tp
    iou = box_iou(gt, pred)  # [n_gt, n_pred]
    for k, t in enumerate(IOU_THRESHOLDS):
        gi, pi = np.nonzero(iou >= t)
        if len(gi) == 0:
            continue
        m = np.stack([gi, pi, iou[gi, pi]], axis=1)
        m = m[m[:, 2].argsort()[::-1]]
        m = m[np.unique(m[:, 1], return_index=True)[1]]
        m = m[np.unique(m[:, 0], return_index=True)[1]]
        tp[m[:, 1].astype(int), k] = True
    return tp


def average_precision(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> np.ndarray:
    """AP per IoU threshold: precision envelope, 101-point interpolation (COCO / Ultralytics)."""
    order = np.argsort(-conf)
    tp = tp[order]
    tpc = tp.cumsum(0)
    fpc = (1 - tp).cumsum(0)
    recall = tpc / (n_gt + 1e-16)
    precision = tpc / (tpc + fpc)
    ap = np.zeros(tp.shape[1])
    x = np.linspace(0, 1, 101)
    for k in range(tp.shape[1]):
        # The (max recall, 0) sentinel makes precision drop to zero right after the highest recall the
        # detector reaches. Without it, np.interp draws a line from the last precision down to (1, 0) and
        # credits recall that was never reached: +1.8 mAP50-95 here, most of it at high IoU thresholds.
        last = recall[-1, k] if len(recall) else 1.0
        r = np.concatenate(([0.0], recall[:, k], [last], [1.0]))
        p = np.concatenate(([1.0], precision[:, k], [0.0], [0.0]))
        p = np.flip(np.maximum.accumulate(np.flip(p)))
        ap[k] = np.trapezoid(np.interp(x, r, p), x)
    return ap


def det_map(dets_dir: Path, stride: int) -> dict:
    tps, confs, n_gt = [], [], 0
    for seq in val_sequences():
        gt = gt_boxes(seq)
        pred = read_mot(dets_dir / f"{seq.name}.txt")
        for frame in range(1, seq_length(seq) + 1, stride):
            g = gt.get(frame, np.zeros((0, 4)))
            p = pred.get(frame, np.zeros((0, 6)))
            n_gt += len(g)
            if len(p):
                tps.append(match(p[:, 1:5], g))
                confs.append(p[:, 5])
    ap = average_precision(np.concatenate(tps), np.concatenate(confs), n_gt)
    return {"mAP50": round(float(ap[0]), 4), "mAP50_95": round(float(ap.mean()), 4), "gt_boxes": n_gt}


# -------------------------------------------------------------------------------------- tracking


class _Dets:
    """The minimal Results-like object Ultralytics' BYTETracker.update() expects."""

    def __init__(self, rows: np.ndarray):
        self.rows = rows  # [n, 6]: id, x1, y1, x2, y2, score
        self.conf = rows[:, 5].astype(np.float32)
        self.cls = np.zeros(len(rows), dtype=np.float32)
        xyxy = rows[:, 1:5].astype(np.float32)
        self.xyxy = xyxy
        self.xywh = np.concatenate([(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]], axis=1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return _Dets(self.rows[idx])


def track_ref(dets_dir: Path, out_dir: Path) -> None:
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    args = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(dets_dir.glob("*.txt")):
        dets = read_mot(f)
        tracker = BYTETracker(args)
        last = max(dets) if dets else 0
        lines = []
        for frame in range(1, last + 1):
            rows = dets.get(frame, np.zeros((0, 6)))
            out = tracker.update(_Dets(rows))
            for x1, y1, x2, y2, tid, s, *_ in out:
                lines.append(f"{frame},{int(tid)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{s:.5f},-1,-1,-1")
        (out_dir / f.name).write_text("\n".join(lines) + "\n")
    print(f"reference tracks written to {out_dir}")


def compare_tracks(a_dir: Path, b_dir: Path) -> dict:
    """Share of output rows that agree (same frame, same ID, box within 0.5 px) between two trackers."""
    same = total = 0
    for fa in sorted(a_dir.glob("*.txt")):
        a, b = read_mot(fa), read_mot(b_dir / fa.name)
        for frame in set(a) | set(b):
            ra = {int(r[0]): r[1:5] for r in a.get(frame, [])}
            rb = {int(r[0]): r[1:5] for r in b.get(frame, [])}
            total += max(len(ra), len(rb))
            same += sum(1 for i, box in ra.items() if i in rb and np.abs(rb[i] - box).max() <= 0.5)
    return {"rows": total, "identical": same, "agreement": round(same / max(total, 1), 5)}


def hota(tracks_dir: Path, name: str) -> dict:
    import trackeval

    seqs = val_sequences()
    tracker_root = tracks_dir.parent
    seqmap = RESULTS / "_seqmap_val.txt"
    seqmap.parent.mkdir(exist_ok=True)
    seqmap.write_text("name\n" + "\n".join(s.name for s in seqs) + "\n")
    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update({"USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_CONFIG": False,
                     "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
                     "PRINT_ONLY_COMBINED": True, "TIME_PROGRESS": False})
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update({
        "GT_FOLDER": str(RAW / "val"),
        "TRACKERS_FOLDER": str(tracker_root),
        "TRACKERS_TO_EVAL": [tracks_dir.name],
        "TRACKER_SUB_FOLDER": "",
        "OUTPUT_FOLDER": str(RESULTS / "_trackeval"),
        "SEQMAP_FILE": str(seqmap),
        "SKIP_SPLIT_FOL": True,
        "BENCHMARK": "SportsMOT",
        "DO_PREPROC": False,  # SportsMOT has one class (player) and no distractor classes
        "PRINT_CONFIG": False,
    })
    evaluator = trackeval.Evaluator(eval_cfg)
    dataset = trackeval.datasets.MotChallenge2DBox(ds_cfg)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    res, _ = evaluator.evaluate([dataset], metrics)
    comb = res["MotChallenge2DBox"][tracks_dir.name]["COMBINED_SEQ"]["pedestrian"]
    return {
        "tracker": name,
        "HOTA": round(float(np.mean(comb["HOTA"]["HOTA"])) * 100, 2),
        "DetA": round(float(np.mean(comb["HOTA"]["DetA"])) * 100, 2),
        "AssA": round(float(np.mean(comb["HOTA"]["AssA"])) * 100, 2),
        "MOTA": round(float(comb["CLEAR"]["MOTA"]) * 100, 2),
        "IDF1": round(float(comb["Identity"]["IDF1"]) * 100, 2),
        "IDSW": int(comb["CLEAR"]["IDSW"]),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pytorch-dets")
    a.add_argument("--weights", type=Path, default=Path("models/yolo26s_sportsmot.pt"))
    a.add_argument("--out-dir", type=Path, required=True)
    a.add_argument("--stride", type=int, default=10)
    a = sub.add_parser("map")
    a.add_argument("--dets-dir", type=Path, required=True)
    a.add_argument("--stride", type=int, default=10)
    a.add_argument("--name", default="")
    a = sub.add_parser("track-ref")
    a.add_argument("--dets-dir", type=Path, required=True)
    a.add_argument("--out-dir", type=Path, required=True)
    a = sub.add_parser("hota")
    a.add_argument("--tracks-dir", type=Path, required=True)
    a.add_argument("--name", default="")
    a = sub.add_parser("compare")
    a.add_argument("--a", type=Path, required=True)
    a.add_argument("--b", type=Path, required=True)
    args = p.parse_args()

    if args.cmd == "pytorch-dets":
        pytorch_dets(args.weights, args.out_dir, args.stride)
    elif args.cmd == "map":
        r = {"name": args.name or args.dets_dir.name, **det_map(args.dets_dir, args.stride)}
        print(json.dumps(r))
        _append(RESULTS / "accuracy_detection.jsonl", r)
    elif args.cmd == "track-ref":
        track_ref(args.dets_dir, args.out_dir)
    elif args.cmd == "hota":
        r = hota(args.tracks_dir, args.name or args.tracks_dir.name)
        print(json.dumps(r))
        _append(RESULTS / "accuracy_tracking.jsonl", r)
    elif args.cmd == "compare":
        r = compare_tracks(args.a, args.b)
        print(json.dumps(r))


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
