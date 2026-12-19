from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_overview_plot(
    split: str,
    suffix: str,
    summary_df: pd.DataFrame,
    meta: dict,
    out_dir: Path,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Left: Accuracy with 95% Wilson / bootstrap intervals
    y_pos = np.arange(len(summary_df))
    errs_lo = np.maximum(0.0, summary_df["acc"] - summary_df["wilson_95_lo"])
    errs_hi = np.maximum(0.0, summary_df["wilson_95_hi"] - summary_df["acc"])
    ax1.barh(
        y_pos,
        summary_df["acc"] * 100,
        xerr=[errs_lo * 100, errs_hi * 100],
        capsize=4,
        color="#4C78A8",
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(summary_df["method"])
    ax1.set_xlabel("Accuracy (%) with 95% Interval")
    ax1.set_title(f"{split.upper()} Accuracy (n={meta['n']})")
    ax1.set_xlim(0, 100)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Right: Routing decision counts
    r2x2 = meta["routing_2x2"]
    labels = [
        "Useful\nUpgrades",
        "Unnecessary\nUpgrades",
        "Missed\nErrors",
        "Both Wrong\n(Esc.)",
    ]
    useful_val = r2x2.get(
        "useful_upgrades_cheap_wrong_esc_router_right",
        r2x2.get("useful_upgrades_cheap_wrong_esc_strong_right", 0),
    )
    unnec_right = r2x2.get("unnecessary_upgrades_cheap_right_esc_router_right", 0)
    unnec_wrong = r2x2.get("unnecessary_upgrades_cheap_right_esc_router_wrong", 0)
    if (unnec_right + unnec_wrong) == 0 and "unnecessary_upgrades_cheap_right_esc" in r2x2:
        unnec_right = r2x2["unnecessary_upgrades_cheap_right_esc"]
    missed_val = r2x2.get("missed_errors_cheap_wrong_no_esc", 0)
    both_wrong_val = r2x2.get("both_wrong_after_escalation", 0)

    x = np.arange(len(labels))
    ax2.bar(
        [0, 2, 3],
        [useful_val, missed_val, both_wrong_val],
        color=["#4C78A8", "#E45756", "#9D755D"],
    )
    ax2.bar(1, unnec_right, color="#EECA3B", label="Unnec. Esc. (Router Right)")
    ax2.bar(1, unnec_wrong, bottom=unnec_right, color="#F58518", label="Unnec. Esc. (Router Wrong)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Questions")
    ax2.set_title(f"Routing Breakdown ({meta['escalations']}/{meta['n']} escalated)")
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out = out_dir / f"overview_{split}{suffix}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def generate_plots(
    split: str,
    suffix: str,
    summary_df: pd.DataFrame,
    subj_df: pd.DataFrame,
    bucket_df: pd.DataFrame,
    routing_2x2: dict[str, int],
    out_dir: Path,
    meta: dict | None = None,
) -> Path:
    meta_obj = (
        meta
        if meta is not None
        else {
            "n": int(summary_df["n"].iloc[0]) if len(summary_df) else 0,
            "escalations": 0,
            "routing_2x2": routing_2x2,
        }
    )
    overview_path = generate_overview_plot(split, suffix, summary_df, meta_obj, out_dir)

    # Secondary breakdown figure: subject, 4-vs-10 option bucket, and cost-per-correct
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    if len(subj_df):
        x = np.arange(len(subj_df))
        w = 0.25
        ax.bar(x - w, subj_df["cheap_acc"] * 100, w, label="Cheap", color="#72B7B2")
        ax.bar(x, subj_df["router_acc"] * 100, w, label="Router", color="#4C78A8")
        ax.bar(x + w, subj_df["strong_acc"] * 100, w, label="Strong", color="#E45756")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}\n(n={n})" for s, n in zip(subj_df["subject"], subj_df["n"])])
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 108)
        ax.legend(frameon=False, fontsize=8)
    ax.set_title("Accuracy by Subject")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax = axes[1]
    if len(bucket_df):
        x = np.arange(len(bucket_df))
        w = 0.25
        ax.bar(x - w, bucket_df["cheap_acc"] * 100, w, label="Cheap", color="#72B7B2")
        ax.bar(x, bucket_df["router_acc"] * 100, w, label="Router", color="#4C78A8")
        ax.bar(x + w, bucket_df["strong_acc"] * 100, w, label="Strong", color="#E45756")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{b}-opt\n(n={n})" for b, n in zip(bucket_df["option_bucket"], bucket_df["n"])])
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 108)
        ax.legend(frameon=False, fontsize=8)
    ax.set_title("Accuracy by Option Split")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax = axes[2]
    cost_methods = [m for m in ["always_cheap_t0_proxy", "router_k3_unanimous", "always_strong"] if m in set(summary_df["method"])]
    sub_c = summary_df.set_index("method").loc[cost_methods]
    labels = ["Cheap", "Router", "Strong"][: len(cost_methods)]
    bars = ax.bar(labels, sub_c["cost_per_correct_usd"] * 100, color=["#72B7B2", "#4C78A8", "#E45756"])
    ax.set_ylabel("Cost / Correct (US cents)")
    ax.set_title("Cost Efficiency")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"{bar.get_height():.2f}¢", ha="center", fontsize=8.5)

    fig.tight_layout()
    breakdowns_path = out_dir / f"breakdowns_{split}{suffix}.png"
    fig.savefig(breakdowns_path, dpi=200)
    plt.close(fig)
    return overview_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--run-tag", default="")
    args = parser.parse_args()

    suffix = f"_{args.run_tag}" if args.run_tag else ""
    out_dir = Path("results")
    df = pd.read_csv(out_dir / f"summary_{args.split}{suffix}.csv")
    meta = json.loads((out_dir / f"analysis_{args.split}{suffix}.json").read_text(encoding="utf-8"))

    subj_path = out_dir / f"breakdown_subject_{args.split}{suffix}.csv"
    bucket_path = out_dir / f"breakdown_bucket_{args.split}{suffix}.csv"
    subj_df = pd.read_csv(subj_path) if subj_path.exists() else pd.DataFrame()
    bucket_df = pd.read_csv(bucket_path) if bucket_path.exists() else pd.DataFrame()

    out = generate_plots(
        split=args.split,
        suffix=suffix,
        summary_df=df,
        subj_df=subj_df,
        bucket_df=bucket_df,
        routing_2x2=meta.get("routing_2x2", {}),
        out_dir=out_dir,
        meta=meta,
    )
    print(f"Saved {out} and results/breakdowns_{args.split}{suffix}.png")


if __name__ == "__main__":
    main()