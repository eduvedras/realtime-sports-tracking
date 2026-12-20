"""Python side of the real-time sports tracking project: data, training, export, evaluation."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "sportsmot"  # extracted MOT-format dataset (never committed: CC BY-NC)
YOLO = DATA / "yolo"  # YOLO-format view of RAW, built from hard links
MODELS = ROOT / "models"  # weights, ONNX, engines (git-ignored)
RESULTS = ROOT / "results"  # metrics JSON, committed
