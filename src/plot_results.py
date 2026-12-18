from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()

    df = pd.read_csv(f"results/summary_{args.split}.csv")
    meta = json.loads(Path(f"results/analysis_{args.split}.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: Accuracy with 95% intervals
    y_pos = range(len(df))
    errs_lo = df["acc"] - df["wilson_95_lo"]
    errs_hi = df["wilson_95_hi"] - df["acc"]
    ax1.barh(list(y_pos), df["acc"] * 100, xerr=[errs_lo * 100, errs_hi * 100], capsize=4)
    ax1.set_yticks(list(y_pos))
    ax1.set_yticklabels(df["method"])
    ax1.set_xlabel("Accuracy (%) with 95% Interval")
    ax1.set_title(f"{args.split.upper()} Accuracy (n={meta['n']})")
    ax1.set_xlim(0, 100)

    # Right: Routing decision counts
    r2x2 = meta["routing_2x2"]
    labels = [
        "Useful\nUpgrades",
        "Unnecessary\nUpgrades",
        "Missed\nErrors",
        "Both Wrong\n(Esc.)",
    ]
    vals = [
        r2x2["useful_upgrades_cheap_wrong_esc_strong_right"],
        r2x2["unnecessary_upgrades_cheap_right_esc"],
        r2x2["missed_errors_cheap_wrong_no_esc"],
        r2x2["both_wrong_after_escalation"],
    ]
    ax2.bar(labels, vals)
    ax2.set_ylabel("Questions")
    ax2.set_title(f"Routing Breakdown ({meta['escalations']}/{meta['n']} escalated)")

    fig.tight_layout()
    out = Path(f"results/overview_{args.split}.png")
    fig.savefig(out, dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()