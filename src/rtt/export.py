"""Export the fine-tuned detector to ONNX and check it matches PyTorch.

The ONNX input is rectangular, 736x1280 (H x W), not 1280x1280: SportsMOT frames are 720x1280,
so a square input would spend ~43% of the compute on padding (see D-04). Batch is dynamic for
the multi-camera stage; TensorRT fixes H and W in its optimization profile.

YOLO26 is end-to-end (NMS-free): the output is [batch, 300, 6] = x1, y1, x2, y2, score, class
in input-pixel coordinates, so the C++ side needs no NMS.

Usage:
  uv run rtt-export                      # models/yolo26s_sportsmot.pt -> models/yolo26s_sportsmot.onnx
Outputs:
  results/export_parity.json             ONNX vs. PyTorch on 50 val images (committed)
"""

import argparse
import json
import shutil
from pathlib import Path

from rtt import MODELS, RESULTS, YOLO

IMGSZ = (736, 1280)  # (H, W), both multiples of 32


def parity(pt: Path, onnx: Path, images: list[Path], iou_min: float, conf_tol: float) -> dict:
    import torch
    from torchvision.ops import box_iou
    from ultralytics import YOLO as Model

    ref, test = Model(str(pt)), Model(str(onnx), task="detect")
    # nms=False selects the NMS-free one-to-one head, the one the export contains. Ultralytics 8.4 defaults to
    # nms=None = one-to-many head + NMS, even for YOLO26, which is a different set of boxes and scores.
    kw = dict(imgsz=IMGSZ, conf=0.25, verbose=False, device="cpu", nms=False)  # same device, head and FP32
    n_ref = n_matched = 0
    worst_conf = 0.0
    worst_iou = 1.0
    for img in images:
        a = ref.predict(img, **kw)[0].boxes
        b = test.predict(img, **kw)[0].boxes
        n_ref += len(a)
        if len(a) == 0:
            continue
        if len(b) == 0:
            worst_iou = 0.0
            continue
        iou = box_iou(a.xyxy, b.xyxy)
        best_iou, j = iou.max(dim=1)
        dconf = (a.conf - b.conf[j]).abs()
        ok = (best_iou >= iou_min) & (dconf <= conf_tol)
        n_matched += int(ok.sum())
        worst_iou = min(worst_iou, float(best_iou.min()))
        worst_conf = max(worst_conf, float(dconf.max()))
    return {
        "images": len(images),
        "pytorch_boxes": n_ref,
        "matched": n_matched,
        "match_rate": round(n_matched / max(n_ref, 1), 4),
        "worst_iou": round(worst_iou, 4),
        "worst_conf_diff": round(worst_conf, 5),
        "criteria": f"IoU >= {iou_min} and |conf diff| <= {conf_tol}, conf >= 0.25",
        "pass": n_matched == n_ref,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, default=MODELS / "yolo26s_sportsmot.pt")
    p.add_argument("--n-images", type=int, default=50)
    p.add_argument("--iou-min", type=float, default=0.95)
    p.add_argument("--conf-tol", type=float, default=0.01)
    args = p.parse_args()

    from ultralytics import YOLO as Model

    # nms=False selects YOLO26's one-to-one (end-to-end) head. Ultralytics' default (nms=None) exports
    # the one-to-many head instead, [batch, 4 + classes, anchors], which would need NMS in C++.
    exported = Model(str(args.weights)).export(
        format="onnx", imgsz=IMGSZ, dynamic=True, simplify=True, half=False, nms=False, device="cpu"
    )
    onnx = args.weights.with_suffix(".onnx")
    if Path(exported).resolve() != onnx.resolve():
        shutil.move(exported, onnx)

    import onnx as onnx_lib

    graph = onnx_lib.load(str(onnx)).graph
    shapes = {
        t.name: [d.dim_param or d.dim_value for d in t.type.tensor_type.shape.dim]
        for t in list(graph.input) + list(graph.output)
    }
    print(f"ONNX tensors: {shapes}")
    out_shape = shapes[graph.output[0].name]
    if out_shape[1:] != [300, 6]:
        raise SystemExit(f"expected end-to-end output [batch, 300, 6], got {out_shape}")

    images = sorted((YOLO / "images" / "val").glob("*.jpg"))
    step = max(len(images) // args.n_images, 1)
    result = parity(args.weights, onnx, images[::step][: args.n_images], args.iou_min, args.conf_tol)
    result["onnx_tensors"] = shapes
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "export_parity.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not result["pass"]:
        raise SystemExit("parity check failed: inspect results/export_parity.json")


if __name__ == "__main__":
    main()
