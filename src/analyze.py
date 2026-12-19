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

from plot_results import generate_plots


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
    b = int(np.sum(a_correct & ~b_correct))
    c = int(np.sum(~a_correct & b_correct))
    if b + c == 0:
        return 1.0
    stat = ((abs(b - c) - 1) ** 2) / (b + c)
    return float(chi2.sf(stat, df=1))


def is_truncated(call: dict[str, Any] | None, cap: int = 1536) -> bool:
    if not isinstance(call, dict):
        return False
    if call.get("finish_reason") == "length":
        return True
    return int(call.get("completion_tokens", 0)) >= cap


def build_group_breakdown(records: list[dict[str, Any]], key: str, pricing: dict[str, dict[str, float]]) -> pd.DataFrame:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(str(r.get(key, "unknown")), []).append(r)

    out_rows = []
    for grp, recs in sorted(groups.items()):
        n_g = len(recs)
        c_acc = np.array([bool(r["correct"]["always_cheap_t0_proxy"]) for r in recs], dtype=bool)
        r_acc = np.array([bool(r["correct"]["router"]) for r in recs], dtype=bool)
        esc = np.array([bool(r.get("escalated", False)) for r in recs], dtype=bool)
        unanimous = np.array([bool(r.get("unanimous", False)) for r in recs], dtype=bool)
        conf_wrong = int((unanimous & ~c_acc).sum())

        s_vals = [
            r["correct"]["always_strong"]
            for r in recs
            if r.get("correct", {}).get("always_strong") is not None
        ]
        s_acc = np.array([bool(v) for v in s_vals], dtype=bool)

        r_cost = sum(
            sum(call_cost_usd(c, pricing) for c in r["cheap_calls"])
            + (call_cost_usd(r.get("strong_call"), pricing) if r.get("escalated") else 0.0)
            for r in recs
        )
        s_cost = sum(call_cost_usd(r.get("strong_call"), pricing) for r in recs)

        out_rows.append({
            key: grp,
            "n": n_g,
            "cheap_acc": float(c_acc.mean()) if n_g else 0.0,
            "router_acc": float(r_acc.mean()) if n_g else 0.0,
            "strong_acc": float(s_acc.mean()) if len(s_acc) else 0.0,
            "escalation_rate": float(esc.mean()) if n_g else 0.0,
            "confident_cheap_failures": conf_wrong,
            "router_usd": float(r_cost),
            "strong_usd": float(s_cost),
        })
    return pd.DataFrame(out_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--run-tag", default="", help="Optional run tag suffix, e.g. run1")
    parser.add_argument("--input", default="", help="Optional explicit path to raw JSONL logs")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating plots")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    pricing = cfg["pricing_usd_per_1m"]
    seed = cfg["analysis"].get("seed")
    rng = np.random.default_rng(42 if seed is None else int(seed))
    n_boot = int(cfg["analysis"]["bootstrap_samples"])
    n_rand = int(cfg["analysis"]["random_router_trials"])

    routing_cfg = cfg.get("routing", {})
    cheap_cap = int(routing_cfg.get("max_tokens_cheap", routing_cfg.get("max_tokens", 1536)))
    strong_cap = int(routing_cfg.get("max_tokens_strong", routing_cfg.get("max_tokens", 1536)))

    run_tag = args.run_tag.strip()
    suffix = f"_{run_tag}" if run_tag else ""
    log_path = Path(args.input) if args.input else Path(f"results/raw_logs_{args.split}{suffix}.jsonl")
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    total_rows = len(records)

    filtered_cheap = [r for r in records if r.get("status") == "filtered_content_policy"]
    filtered_strong = [r for r in records if r.get("status") == "filtered_content_policy_strong"]
    filtered_length_truncation = [r for r in records if r.get("status") == "filtered_length_truncation"]
    replaced_count = sum(1 for r in records if r.get("replaced_id"))

    valid_records = [
        r for r in records
        if r.get("status") not in (
            "filtered_content_policy",
            "filtered_exhausted",
            "filtered_length_truncation",
        )
        and r.get("correct", {}).get("always_cheap_t0_proxy") is not None
        and r.get("correct", {}).get("router") is not None
        and r.get("correct", {}).get("always_strong") is not None
        and isinstance(r.get("strong_call"), dict)
        and len(r.get("cheap_calls") or []) > 0
    ]

    if filtered_cheap or filtered_strong or filtered_length_truncation:
        print(
            f"Excluding {len(filtered_cheap)} cheap-filtered, {len(filtered_strong)} strong-filtered, "
            f"and {len(filtered_length_truncation)} length-truncated rows from paired metrics "
            f"(using {len(valid_records)}/{total_rows} complete paired rows)."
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

    # Latency summaries (seconds)
    cheap_lat = [float(c["latency_s"]) for r in valid_records for c in r["cheap_calls"] if "latency_s" in c]
    strong_lat = [float(r["strong_call"]["latency_s"]) for r in valid_records if isinstance(r.get("strong_call"), dict) and "latency_s" in r["strong_call"]]
    router_lat = [
        sum(float(c.get("latency_s", 0.0)) for c in r["cheap_calls"])
        + (float(r["strong_call"].get("latency_s", 0.0)) if r.get("escalated") and isinstance(r.get("strong_call"), dict) else 0.0)
        for r in valid_records
    ]

    # Truncation counts across all ok rows
    ok_records = [r for r in records if r.get("status") in ("ok", "filtered_content_policy_strong")]
    cheap_trunc = sum(1 for r in ok_records for c in (r.get("cheap_calls") or []) if is_truncated(c, cheap_cap))
    cheap_calls_total = sum(len(r.get("cheap_calls") or []) for r in ok_records)
    strong_trunc = sum(1 for r in ok_records if is_truncated(r.get("strong_call"), strong_cap))
    strong_calls_total = sum(1 for r in ok_records if isinstance(r.get("strong_call"), dict))

    # Matched random upgrade baseline
    m_upgrades = int(escalated.sum())
    rand_accs, rand_costs = [], []
    for _ in range(n_rand):
        rand_mask = np.zeros(n, dtype=bool)
        if 0 < m_upgrades < n:
            rand_mask[rng.choice(n, size=m_upgrades, replace=False)] = True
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
    boot_acc_diff, boot_cpc_diff = [], []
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

    strong_total = float(strong_cost.sum())
    strong_correct = int(strong_acc.sum())
    strong_cpc = strong_total / strong_correct if strong_correct else float("inf")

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
        rows.append({
            "method": name,
            "n": n,
            "correct": correct_cnt,
            "acc": float(acc.mean()) if n else 0.0,
            "wilson_95_lo": lo,
            "wilson_95_hi": hi,
            "total_usd": total_usd,
            "cost_savings_vs_strong_pct": (1.0 - total_usd / strong_total) * 100.0 if strong_total > 0 else 0.0,
            "cost_per_correct_usd": cpc,
            "cpc_savings_vs_strong_pct": (1.0 - cpc / strong_cpc) * 100.0 if np.isfinite(strong_cpc) and strong_cpc > 0 else 0.0,
        })

    rand_acc_mean = float(np.mean(rand_accs)) if rand_accs else 0.0
    rand_cpc_mean = float(np.mean(rand_costs)) if rand_costs else float("nan")
    rows.append({
        "method": f"random_matched_M{m_upgrades}",
        "n": n,
        "correct": rand_acc_mean * n if n else 0.0,
        "acc": rand_acc_mean,
        "wilson_95_lo": float(np.percentile(rand_accs, 2.5)) if rand_accs else 0.0,
        "wilson_95_hi": float(np.percentile(rand_accs, 97.5)) if rand_accs else 0.0,
        "total_usd": float("nan"),
        "cost_savings_vs_strong_pct": float("nan"),
        "cost_per_correct_usd": rand_cpc_mean,
        "cpc_savings_vs_strong_pct": (1.0 - rand_cpc_mean / strong_cpc) * 100.0 if np.isfinite(rand_cpc_mean) and strong_cpc > 0 else float("nan"),
    })

    df = pd.DataFrame(rows)
    out_dir = Path("results") / run_tag if run_tag else Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"summary_{args.split}{suffix}.csv", index=False)

    # Markdown & LaTeX summary tables
    md_lines = [
        "| Method | n | Acc | 95% Wilson CI | Total USD | Cost vs. Strong | Cost/Correct | CPC vs. Strong |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        cost_str = f"${r['total_usd']:.4f}" if np.isfinite(r["total_usd"]) else "—"
        csav_str = f"{r['cost_savings_vs_strong_pct']:+.1f}%" if np.isfinite(r["cost_savings_vs_strong_pct"]) else "—"
        cpc_str = f"${r['cost_per_correct_usd']:.5f}" if np.isfinite(r["cost_per_correct_usd"]) else "—"
        psav_str = f"{r['cpc_savings_vs_strong_pct']:+.1f}%" if np.isfinite(r["cpc_savings_vs_strong_pct"]) else "—"
        md_lines.append(
            f"| {r['method']} | {int(r['n'])} | {r['acc']*100:.1f}% | "
            f"[{r['wilson_95_lo']*100:.1f}%, {r['wilson_95_hi']*100:.1f}%] | "
            f"{cost_str} | {csav_str} | {cpc_str} | {psav_str} |"
        )
    (out_dir / f"summary_{args.split}{suffix}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / f"table_latex_{args.split}{suffix}.tex").write_text(df.to_latex(index=False, float_format="%.4f"), encoding="utf-8")

    # Group breakdowns
    subj_df = build_group_breakdown(valid_records, "subject", pricing)
    bucket_df = build_group_breakdown(valid_records, "option_bucket", pricing)
    subj_df.to_csv(out_dir / f"breakdown_subject_{args.split}{suffix}.csv", index=False)
    bucket_df.to_csv(out_dir / f"breakdown_bucket_{args.split}{suffix}.csv", index=False)

    routing_2x2 = {
        "useful_upgrades_cheap_wrong_esc_router_right": int((~cheap_acc & escalated & router_acc).sum()),
        "both_wrong_after_escalation": int((~cheap_acc & escalated & ~router_acc).sum()),
        "missed_errors_cheap_wrong_no_esc": int((~cheap_acc & ~escalated).sum()),
        "unnecessary_upgrades_cheap_right_esc_router_right": int((cheap_acc & escalated & router_acc).sum()),
        "unnecessary_upgrades_cheap_right_esc_router_wrong": int((cheap_acc & escalated & ~router_acc).sum()),
        "correctly_kept_cheap_right_no_esc": int((cheap_acc & ~escalated).sum()),
    }

    summary = {
        "split": args.split,
        "total_rows": total_rows,
        "n": n,
        "replaced_via_backfill": replaced_count,
        "filtered_content_policy_cheap": len(filtered_cheap),
        "filtered_content_policy_strong": len(filtered_strong),
        "filtered_length_truncation": len(filtered_length_truncation),
        "truncation": {
            "cheap_calls_at_cap": cheap_trunc,
            "cheap_calls_total": cheap_calls_total,
            "strong_calls_at_cap": strong_trunc,
            "strong_calls_total": strong_calls_total,
        },
        "latency_mean_s": {
            "cheap_call": float(np.mean(cheap_lat)) if cheap_lat else 0.0,
            "strong_call": float(np.mean(strong_lat)) if strong_lat else 0.0,
            "router_per_item": float(np.mean(router_lat)) if router_lat else 0.0,
        },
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
        "routing_2x2": routing_2x2,
    }
    (out_dir / f"analysis_{args.split}{suffix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(df.to_string(index=False))
    print("\nRouting breakdown:", json.dumps(routing_2x2, indent=2))
    print(f"McNemar p (router vs strong): {summary['mcnemar_p_router_vs_strong']:.4g}")

    if not args.no_plots and n > 0:
        plot_path = generate_plots(
            split=args.split,
            suffix=suffix,
            summary_df=df,
            subj_df=subj_df,
            bucket_df=bucket_df,
            routing_2x2=routing_2x2,
            out_dir=out_dir,
            meta=summary,
        )
        print(f"Saved plot -> {plot_path}")


if __name__ == "__main__":
    main()