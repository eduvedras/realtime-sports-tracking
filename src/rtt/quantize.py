r"""INT8 post-training quantization with NVIDIA ModelOpt (explicit quantization).

ModelOpt runs the FP32 ONNX model on calibration frames, collects activation ranges, and writes a new
ONNX graph with QuantizeLinear/DequantizeLinear (Q/DQ) pairs around the layers it quantizes. TensorRT
then builds INT8 kernels exactly where the Q/DQ nodes are ("explicit" quantization). The older
"implicit" path - a calibrator class inside the TensorRT build - is deprecated in TensorRT 10.

Calibration frames come from the train split (never val), preprocessed exactly like inference:
letterbox to 736x1280, RGB, /255, CHW.

Usage (ModelOpt needs its own environment, see scripts/quantize.ps1):
  .\scripts\quantize.ps1               # models/yolo26s_sportsmot.onnx -> models/yolo26s_sportsmot.int8.onnx
"""

import argparse
from pathlib import Path

import numpy as np

from rtt import MODELS, YOLO

H, W = 736, 1280


def letterbox(img_bgr: np.ndarray) -> np.ndarray:
    import cv2

    h, w = img_bgr.shape[:2]
    r = min(H / h, W / w)
    nw, nh = round(w * r), round(h * r)
    if (nw, nh) != (w, h):
        img_bgr = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = round((H - nh) / 2 - 0.1), round((W - nw) / 2 - 0.1)
    out = np.full((H, W, 3), 114, np.uint8)
    out[top : top + nh, left : left + nw] = img_bgr
    return out[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0  # BGR->RGB, HWC->CHW


def calibration_batch(n: int, seed: int = 0) -> np.ndarray:
    import cv2

    images = sorted((YOLO / "images" / "train").glob("*.jpg"))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(images), size=min(n, len(images)), replace=False)
    return np.stack([letterbox(cv2.imread(str(images[i]))) for i in sorted(pick)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", type=Path, default=MODELS / "yolo26s_sportsmot.onnx")
    # 32 frames in one pass: ~2 min on the CPU and fits in 32 GB of RAM. ORT's entropy calibrator keeps every
    # calibrated activation of every frame, so memory grows linearly with --n-calib; past ~32 frames at
    # 736x1280 use --per-node, which bounds memory but runs the graph node by node (~2 min per frame).
    p.add_argument("--n-calib", type=int, default=32)
    p.add_argument("--method", default="entropy", choices=["entropy", "max"])
    p.add_argument("--per-node", action="store_true", help="calibrate one node at a time: bounded memory, ~50x slower")
    args = p.parse_args()

    from modelopt.onnx.quantization import quantize

    out = args.onnx.with_suffix(".int8.onnx")
    data = calibration_batch(args.n_calib)
    print(f"calibrating on {len(data)} train frames ({data.nbytes / 2**30:.1f} GB), method={args.method}")
    quantize(
        onnx_path=str(args.onnx),
        quantize_mode="int8",
        calibration_data={"images": data},
        calibration_method=args.method,
        calibrate_per_node=args.per_node,
        output_path=str(out),
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
