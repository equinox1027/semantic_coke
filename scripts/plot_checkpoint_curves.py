#!/usr/bin/env python
"""Plot training loss and checkpoint evaluation metric curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_loss_history(trainer_state: Path) -> pd.DataFrame:
    if not trainer_state.exists():
        return pd.DataFrame()
    state = json.loads(trainer_state.read_text(encoding="utf-8"))
    rows = [
        {"step": item["step"], "loss": item["loss"]}
        for item in state.get("log_history", [])
        if "step" in item and "loss" in item
    ]
    return pd.DataFrame(rows)


def save_line_plot(df: pd.DataFrame, x: str, y: str, output: Path, ylabel: str | None = None) -> None:
    if y not in df.columns or len(df) == 0:
        return
    plt.figure(figsize=(8, 5))
    plt.plot(df[x], df[y], marker="o")
    plt.xlabel("step")
    plt.ylabel(ylabel or y)
    plt.grid(True, axis="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def save_combined_metrics(metrics: pd.DataFrame, output: Path) -> None:
    required = ["Known Acc", "Unknown Acc", "Score"]
    if any(col not in metrics.columns for col in required) or len(metrics) == 0:
        return
    plt.figure(figsize=(9, 5))
    for col in required:
        plt.plot(metrics["step"], metrics[col], marker="o", label=col)
    plt.xlabel("step")
    plt.ylabel("metric")
    plt.ylim(0, 1)
    plt.grid(True, axis="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics_csv", required=True)
    parser.add_argument("--trainer_state", default=None, help="Path to trainer_state.json.")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    metrics = pd.read_csv(Path(args.metrics_csv).expanduser())
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    save_combined_metrics(metrics, output_dir / "known_unknown_score_combined.png")
    for metric in [
        "Known Acc",
        "Unknown Acc",
        "Score",
        "overall_accuracy",
        "abstain_rate",
        "wrong_rate",
    ]:
        save_line_plot(metrics, "step", metric, output_dir / f"{metric.lower().replace(' ', '_')}.png")

    if args.trainer_state:
        loss_df = load_loss_history(Path(args.trainer_state).expanduser())
        if len(loss_df):
            loss_df.to_csv(output_dir / "loss_history.csv", index=False)
            save_line_plot(loss_df, "step", "loss", output_dir / "training_loss.png")

    summary = {
        "metrics_csv": str(Path(args.metrics_csv).expanduser()),
        "trainer_state": str(Path(args.trainer_state).expanduser()) if args.trainer_state else None,
        "output_dir": str(output_dir),
    }
    (output_dir / "plot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
