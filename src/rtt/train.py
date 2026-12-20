"""Fine-tune YOLO26s on SportsMOT players, then log accuracy and PyTorch latency.

Usage:
  uv run rtt-train --batch 4             # 30 epochs at 1280 (batch 4 = 5.6 GB, fits the 8 GB laptop GPU)
  uv run rtt-train --epochs 1 --fraction 0.05   # smoke test, a few minutes
  uv run rtt-train --val-only            # re-validate models/yolo26s_sportsmot.pt
  uv run rtt-train --resume --workers 2  # continue an interrupted run (fewer workers = less host RAM)
Outputs:
  models/yolo26s_sportsmot.pt            best weights (git-ignored)
  results/detector_pytorch.json          mAP50, mAP50-95, per-image latency (committed)
"""

import argparse
import json
import shutil
from pathlib import Path

from rtt import MODELS, RESULTS, YOLO


def train(args: argparse.Namespace, data: Path, dst: Path) -> tuple[int, int]:
    from ultralytics import YOLO as Model

    if args.resume:
        # Continue an interrupted run from its last checkpoint: same schedule, optimizer state and epoch count.
        # Only memory-related settings such as workers may change on resume.
        last = MODELS.parent / "runs" / args.name / "weights" / "last.pt"
        model = Model(str(last))
        model.train(resume=True, workers=args.workers)
        shutil.copy(model.trainer.best, dst)
        return model.trainer.epoch + 1, model.trainer.batch_size

    model = Model(args.model)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        # -1 = AutoBatch. On this GPU it picks 2: its batch-8 probe spills past 8 GB into WDDM shared memory,
        # which skews the fit. Batch 4 measured 5.6 GB and ~19 img/s vs ~16 img/s at batch 2.
        batch=int(args.batch) if args.batch.is_integer() else args.batch,  # 0.7 = 70% of GPU memory
        fraction=args.fraction,
        workers=args.workers,
        single_cls=True,
        patience=10,
        project=str(MODELS.parent / "runs"),
        name=args.name,
        exist_ok=True,
    )
    shutil.copy(model.trainer.best, dst)
    return model.trainer.epoch + 1, model.trainer.batch_size


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="yolo26s.pt", help="COCO-pretrained starting point")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=1280, help="players are small in wide shots; see D-04")
    p.add_argument("--batch", type=float, default=-1, help="-1 = auto batch (~60%% of GPU memory), 16 = fixed, 0.7 = auto for 70%%")
    p.add_argument("--fraction", type=float, default=1.0, help="share of train images to use")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--name", default="yolo26s_sportsmot")
    p.add_argument("--val-only", action="store_true", help="skip training; validate models/<name>.pt")
    p.add_argument("--resume", action="store_true", help="continue runs/<name>/weights/last.pt after an interruption")
    args = p.parse_args()

    from ultralytics import YOLO as Model

    data = YOLO / "sportsmot.yaml"
    if not data.exists():
        raise SystemExit("run `uv run rtt-data convert` first")
    MODELS.mkdir(exist_ok=True)
    dst = MODELS / f"{args.name}.pt"

    out = {"model": args.model, "imgsz": args.imgsz, "val_split": "SportsMOT val, every 10th frame"}
    if not args.val_only:
        out["epochs_run"], out["batch"] = train(args, data, dst)
    else:
        prev = RESULTS / "detector_pytorch.json"
        if prev.exists():  # keep the training facts from the run that produced the weights
            old = json.loads(prev.read_text())
            out.update({k: old[k] for k in ("epochs_run", "batch") if k in old})

    # Validate the best weights the way the C++ pipeline runs them: rectangular 1280-wide input, NMS-free
    # one-to-one head (nms=False). Ultralytics 8.4 defaults to the one-to-many head + NMS (nms=None), which is
    # also what the per-epoch validation during training scored; report both so the gap is visible.
    heads = {}
    for name, nms in (("nms_free", False), ("one2many_nms", None)):
        m = Model(str(dst)).val(data=str(data), imgsz=args.imgsz, rect=True, batch=1, plots=False, nms=nms)
        heads[name] = {
            "mAP50": round(float(m.box.map50), 4),
            "mAP50_95": round(float(m.box.map), 4),
            "latency_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
        }
    out.update(heads["nms_free"])
    out["heads"] = heads
    out["note"] = (
        "PyTorch FP32, batch 1, Ultralytics pipeline; Windows/WDDM laptop RTX 3070. "
        "Top-level numbers are the NMS-free head, the one exported to ONNX/TensorRT."
    )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "detector_pytorch.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"weights: {dst}")


if __name__ == "__main__":
    main()
