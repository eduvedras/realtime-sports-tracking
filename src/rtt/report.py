"""Turn benchmark JSON (results/bench/*.json, written by rtt_run --bench) into the README results table
and charts.

Usage:
  uv run rtt-report                 # -> results/RESULTS.md, results/latency.png, results/batching.png

Each configuration has two files: <name>.json (unpaced: maximum throughput) and <name>_rt.json (frames
released at the source rate, like a live camera: latency). Unpaced latency is mostly queueing time, so the
table takes FPS from the unpaced run and end-to-end latency from the live run.

Per-stage times come from the unpaced run. At 25 fps the GPU idles most of each 40 ms frame period and the laptop
driver drops it into low-power states (median SM clock 390 MHz vs. 1710 MHz unpaced, measured with nvidia-smi),
so live stage times measure power management rather than the stages: FP16 inference 3.6 ms unpaced, 11.9 ms live.
"""

import json
from pathlib import Path

from rtt import RESULTS

STAGES = ["decode", "preprocess", "inference", "download", "postprocess", "track", "overlay", "encode"]


def load(pattern: str) -> list[dict]:
    """Unpaced results matching pattern, each with its live-paced twin under "rt" (if measured)."""
    rows = []
    for f in sorted((RESULTS / "bench").glob(pattern)):
        if f.stem.endswith("_rt"):
            continue
        d = json.loads(f.read_text())
        d["_file"] = f.stem
        rt = f.with_name(f.stem + "_rt.json")
        d["rt"] = json.loads(rt.read_text()) if rt.exists() else None
        rows.append(d)
    return rows


def live(r: dict) -> dict:
    return r["rt"] or r  # fall back to the unpaced run if no live run exists


def keeps_up(r: dict) -> bool:
    """No backlog at the live rate: sustained cameras x 25 fps, and p99 latency under 100 ms (2.5 frame periods).
    A pipeline slightly faster than 25 fps on average can still fall behind on slow frames and never recover."""
    if not r["rt"]:
        return False
    target = 25.0 * r["config"].get("cameras", 1)
    return r["rt"]["fps"] >= 0.98 * target and r["rt"]["e2e_ms"]["p99"] <= 100.0


def table(rows: list[dict]) -> str:
    base = rows[0]["fps"] if rows else 1
    out = [
        "| # | Configuration | Max FPS | Speed-up | Live p50 (ms) | Live p99 (ms) | Keeps up live | "
        + " | ".join(STAGES) + " | GPU MB |",
        "|---|---|---|---|---|---|---|" + "---|" * len(STAGES) + "---|",
    ]
    for i, r in enumerate(rows):
        lv = live(r)
        st = r.get("stages_ms", {})  # unpaced: full clocks (see module docstring)
        cells = [f"{st[s]['p50']:.2f}" if s in st else "-" for s in STAGES]
        keeps = "yes" if keeps_up(r) else ("no" if r["rt"] else "-")
        out.append(
            f"| {i} | {r['label']} | {r['fps']:.1f} | {r['fps'] / base:.1f}x | {lv['e2e_ms']['p50']:.1f} | "
            f"{lv['e2e_ms']['p99']:.1f} | {keeps} | " + " | ".join(cells) + f" | {r['gpu_mem_mb']:.0f} |"
        )
    return "\n".join(out)


def charts(rows: list[dict], batch_rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if rows:
        fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.5))
        labels = [r["label"] for r in rows][::-1]
        left = [0.0] * len(rows)
        colors = plt.get_cmap("tab10").colors
        for k, s in enumerate(STAGES):
            vals = [r.get("stages_ms", {}).get(s, {}).get("p50", 0) for r in rows][::-1]
            ax.barh(labels, vals, left=left, label=s, color=colors[k % 10])
            left = [a + b for a, b in zip(left, vals)]
        ax.set_xlabel("median time per stage, unpaced at full GPU clocks (ms)")
        ax.set_title("Where each frame's time goes, per optimization step")
        ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
        fig.tight_layout()
        fig.savefig(RESULTS / "latency.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    if batch_rows:
        batch_rows = sorted(batch_rows, key=lambda r: r["config"]["cameras"])
        cams = [r["config"]["cameras"] for r in batch_rows]
        pos = range(len(cams))
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
        a1.bar(pos, [r["fps"] for r in batch_rows], color="#4a4a48", label="max throughput (unpaced)")
        a1.plot(pos, [25 * c for c in cams], "o--", color="#c8a800", label="needed: 25 fps x cameras")
        a1.set_xticks(list(pos), [str(c) for c in cams])
        a1.set_xlabel("cameras (batch size)")
        a1.set_ylabel("frames/s, all cameras")
        a1.set_title("Capacity")
        a1.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
        a2.plot(pos, [live(r)["e2e_ms"]["p50"] for r in batch_rows], "o-", color="#4a4a48", label="p50")
        a2.plot(pos, [live(r)["e2e_ms"]["p99"] for r in batch_rows], "s--", color="#c8a800", label="p99")
        a2.set_xticks(list(pos), [str(c) for c in cams])
        a2.set_ylim(bottom=0)
        a2.set_xlabel("cameras (batch size)")
        a2.set_ylabel("end-to-end latency at 25 fps per camera (ms)")
        a2.set_title("Live latency")
        a2.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
        fig.suptitle("Multi-camera batching (INT8, pipelined)")
        fig.tight_layout()
        fig.savefig(RESULTS / "batching.png", dpi=130, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    rows = load("row*.json")
    batch_rows = load("batch*.json")
    md = ["# Results", "",
          "Max FPS and stage times (median ms) from unpaced runs; live p50/p99 = end-to-end latency with frames "
          "released at 25 fps per camera. Keeps up live = no backlog (p99 under 100 ms). Median of 3 runs.", "",
          table(rows), ""]
    if batch_rows:
        md += ["## Multi-camera batching", "", table(sorted(batch_rows, key=lambda r: r["config"]["cameras"])), ""]
    for name in ("accuracy_detection.jsonl", "accuracy_tracking.jsonl"):
        f = RESULTS / name
        if f.exists():
            recs = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
            if recs:
                keys = list(recs[0].keys())
                md += [f"## {name.split('.')[0].replace('_', ' ').title()}", "",
                       "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
                md += ["| " + " | ".join(str(r.get(k, "")) for k in keys) + " |" for r in recs]
                md.append("")
    if rows:
        env = rows[0]["env"]
        md.append(f"Measured on {env['gpu']}, {env['os']}, CUDA {env['cuda_runtime']}, TensorRT {env['tensorrt']}.")
    (RESULTS / "RESULTS.md").write_text("\n".join(md) + "\n")
    charts(rows, batch_rows)
    print((RESULTS / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
