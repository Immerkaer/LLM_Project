from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import chi2
import yaml


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def call_cost_usd(call: dict[str, Any] | None, pricing: dict[str, dict[str, float]]) -> float:
    if not isinstance(call, dict):
        return 0.0
    model = call.get("model", "")
    rates = pricing.get(model)
    if not rates:
        return 0.0
    return (
        call.get("prompt_tokens", 0) * rates["input"]
        + call.get("completion_tokens", 0) * rates["output"]
    ) / 1_000_000.0


def mcnemar_exact_mid_p(a_correct: np.ndarray, b_correct: np.ndarray) -> float:
    # b = A right & B wrong; c = A wrong & B right
    b = int(np.sum(a_correct & ~b_correct))
    c = int(np.sum(~a_correct & b_correct))
    if b + c == 0:
        return 1.0
    stat = ((abs(b - c) - 1) ** 2) / (b + c)
    return float(chi2.sf(stat, df=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--run-tag", default="", help="Optional run tag suffix, e.g. run1")
    parser.add_argument("--input", default="", help="Optional explicit path to raw JSONL logs")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("config.yaml").read_text())
    pricing = cfg["pricing_usd_per_1m"]
    rng = np.random.default_rng(cfg["analysis"]["seed"])
    n_boot = int(cfg["analysis"]["bootstrap_samples"])
    n_rand = int(cfg["analysis"]["random_router_trials"])

    if args.input:
        log_path = Path(args.input)
    else:
        suffix = f"_{args.run_tag}" if args.run_tag else ""
        log_path = Path(f"results/raw_logs_{args.split}{suffix}.jsonl")
    records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    total_rows = len(records)

    filtered_cheap = [r for r in records if r.get("status") == "filtered_content_policy"]
    filtered_strong = [r for r in records if r.get("status") == "filtered_content_policy_strong"]

    # Keep all records that have valid cheap & router outcomes; also require strong for paired strong stats.
    valid_records = [
        r for r in records
        if r.get("status") != "filtered_content_policy"
        and r.get("correct", {}).get("always_cheap_t0_proxy") is not None
        and r.get("correct", {}).get("router") is not None
        and r.get("correct", {}).get("always_strong") is not None
        and isinstance(r.get("strong_call"), dict)
        and len(r.get("cheap_calls") or []) > 0
    ]

    if filtered_cheap or filtered_strong:
        print(
            f"Excluding {len(filtered_cheap)} cheap-filtered and {len(filtered_strong)} strong-filtered "
            f"rows from paired metrics (using {len(valid_records)}/{total_rows} complete paired rows)."
        )

    n = len(valid_records)
    cheap_acc = np.array([bool(r["correct"]["always_cheap_t0_proxy"]) for r in valid_records], dtype=bool)
    strong_acc = np.array([bool(r["correct"]["always_strong"]) for r in valid_records], dtype=bool)
    router_acc = np.array([bool(r["correct"]["router"]) for r in valid_records], dtype=bool)
    escalated = np.array([bool(r.get("escalated", False)) for r in valid_records], dtype=bool)

    cheap_cost = np.array([call_cost_usd(r["cheap_calls"][0], pricing) for r in valid_records], dtype=float)
    strong_cost = np.array([call_cost_usd(r.get("strong_call"), pricing) for r in valid_records], dtype=float)
    router_cost = np.array(
        [
            sum(call_cost_usd(c, pricing) for c in r["cheap_calls"])
            + (call_cost_usd(r.get("strong_call"), pricing) if r.get("escalated") else 0.0)
            for r in valid_records
        ],
        dtype=float,
    )

    # Matched random upgrade baseline (same count M as router)
    m_upgrades = int(escalated.sum())
    rand_accs = []
    rand_costs = []
    for _ in range(n_rand):
        rand_mask = np.zeros(n, dtype=bool)
        if 0 < m_upgrades < n:
            idx = rng.choice(n, size=m_upgrades, replace=False)
            rand_mask[idx] = True
        elif m_upgrades >= n and n > 0:
            rand_mask[:] = True
        r_acc = np.where(rand_mask, strong_acc, cheap_acc)
        r_cost = np.array(
            [
                sum(call_cost_usd(c, pricing) for c in valid_records[i]["cheap_calls"])
                + (strong_cost[i] if rand_mask[i] else 0.0)
                for i in range(n)
            ],
            dtype=float,
        )
        rand_accs.append(r_acc.mean() if n else 0.0)
        rand_costs.append(r_cost.sum() / max(1, int(r_acc.sum())))

    # Paired bootstrap for router vs strong deltas
    boot_acc_diff = []
    boot_cpc_diff = []
    for _ in range(n_boot):
        if n == 0:
            break
        samp = rng.integers(0, n, size=n)
        r_correct = int(router_acc[samp].sum())
        s_correct = int(strong_acc[samp].sum())
        boot_acc_diff.append(router_acc[samp].mean() - strong_acc[samp].mean())
        r_cpc = router_cost[samp].sum() / r_correct if r_correct else np.inf
        s_cpc = strong_cost[samp].sum() / s_correct if s_correct else np.inf
        if np.isfinite(r_cpc) and np.isfinite(s_cpc):
            boot_cpc_diff.append(r_cpc - s_cpc)

    rows = []
    for name, acc, cost in [
        ("always_cheap_t0_proxy", cheap_acc, cheap_cost),
        ("always_strong", strong_acc, strong_cost),
        ("router_k3_unanimous", router_acc, router_cost),
    ]:
        lo, hi = wilson_ci(int(acc.sum()), n)
        correct_cnt = int(acc.sum())
        total_usd = float(cost.sum())
        cpc = total_usd / correct_cnt if correct_cnt else float("inf")
        rows.append(
            {
                "method": name,
                "n": n,
                "correct": correct_cnt,
                "acc": float(acc.mean()) if n else 0.0,
                "wilson_95_lo": lo,
                "wilson_95_hi": hi,
                "total_usd": total_usd,
                "cost_per_correct_usd": cpc,
            }
        )

    rows.append(
        {
            "method": f"random_matched_M{m_upgrades}",
            "n": n,
            "correct": float(np.mean(rand_accs) * n) if n else 0.0,
            "acc": float(np.mean(rand_accs)) if rand_accs else 0.0,
            "wilson_95_lo": float(np.percentile(rand_accs, 2.5)) if rand_accs else 0.0,
            "wilson_95_hi": float(np.percentile(rand_accs, 97.5)) if rand_accs else 0.0,
            "total_usd": float("nan"),
            "cost_per_correct_usd": float(np.mean(rand_costs)) if rand_costs else float("nan"),
        }
    )

    df = pd.DataFrame(rows)
    out_csv = Path(f"results/summary_{args.split}.csv")
    df.to_csv(out_csv, index=False)

    # 2x2 routing confusion matrix (cheap correctness vs escalation)
    useful_upgrades = int((~cheap_acc & escalated & strong_acc).sum())
    both_wrong_after_esc = int((~cheap_acc & escalated & ~strong_acc).sum())
    missed_errors = int((~cheap_acc & ~escalated).sum())
    unnecessary_upgrades = int((cheap_acc & escalated).sum())
    correctly_kept = int((cheap_acc & ~escalated).sum())

    summary = {
        "split": args.split,
        "total_rows": total_rows,
        "n": n,
        "filtered_content_policy_cheap": len(filtered_cheap),
        "filtered_content_policy_strong": len(filtered_strong),
        "escalations": m_upgrades,
        "escalation_rate": m_upgrades / n if n else 0.0,
        "mcnemar_p_router_vs_strong": mcnemar_exact_mid_p(router_acc, strong_acc),
        "bootstrap_acc_diff_router_minus_strong_95ci": [
            float(np.percentile(boot_acc_diff, 2.5)) if boot_acc_diff else 0.0,
            float(np.percentile(boot_acc_diff, 97.5)) if boot_acc_diff else 0.0,
        ],
        "bootstrap_cpc_diff_router_minus_strong_95ci": [
            float(np.percentile(boot_cpc_diff, 2.5)) if boot_cpc_diff else 0.0,
            float(np.percentile(boot_cpc_diff, 97.5)) if boot_cpc_diff else 0.0,
        ],
        "routing_2x2": {
            "useful_upgrades_cheap_wrong_esc_strong_right": useful_upgrades,
            "both_wrong_after_escalation": both_wrong_after_esc,
            "missed_errors_cheap_wrong_no_esc": missed_errors,
            "unnecessary_upgrades_cheap_right_esc": unnecessary_upgrades,
            "correctly_kept_cheap_right_no_esc": correctly_kept,
        },
    }
    Path(f"results/analysis_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print(df.to_string(index=False))
    print("\nRouting breakdown:", json.dumps(summary["routing_2x2"], indent=2))
    print(f"McNemar p (router vs strong): {summary['mcnemar_p_router_vs_strong']:.4g}")


if __name__ == "__main__":
    main()