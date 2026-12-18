from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
import yaml
from datasets import load_dataset

LETTERS = list("ABCDEFGHIJ")


def format_options(options: list[str], gold_idx: int, target_k: int, rng: random.Random):
    if target_k == 10 or len(options) <= 4:
        return options, LETTERS[gold_idx], len(options)
    distractors = [i for i in range(len(options)) if i != gold_idx]
    picked = sorted([gold_idx] + rng.sample(distractors, k=3))
    new_opts = [options[i] for i in picked]
    new_gold_idx = picked.index(gold_idx)
    return new_opts, LETTERS[new_gold_idx], 4


def get_gold_idx(item: dict) -> int:
    if "answer_index" in item and item["answer_index"] is not None:
        return int(item["answer_index"])
    ans = str(item["answer"]).strip().upper()
    return LETTERS.index(ans)


def build_split(rows: list[dict], subjects: list[str], target_n: int, option_split: dict[str, float], seed: int, reserve_per_subject: int):
    rng = random.Random(seed)
    by_subj: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        subj = r.get("category")
        if subj in subjects and len(r.get("options", [])) >= 6:
            by_subj[subj].append(r)

    per_subj = target_n // len(subjects)
    rem = target_n % len(subjects)

    selected, reserve = [], []
    for s_idx, subj in enumerate(subjects):
        pool = list(by_subj[subj])
        rng.shuffle(pool)
        take = per_subj + (1 if s_idx < rem else 0)
        n_four_subj = round(take * float(option_split["four"]))

        for j, item in enumerate(pool[:take]):
            bucket = "four" if j < n_four_subj else "ten"
            gold_idx = get_gold_idx(item)
            opts, gold_letter, n_opts = format_options(
                item["options"], gold_idx, 4 if bucket == "four" else 10, rng
            )
            selected.append({
                "id": f"{subj}_{item['question_id']}",
                "subject": subj,
                "question": item["question"],
                "options": opts,
                "num_options": n_opts,
                "option_bucket": bucket,
                "answer": gold_letter,
            })

        for item in pool[take : take + reserve_per_subject]:
            reserve.append({
                "id": f"{subj}_{item['question_id']}",
                "subject": subj,
                "question": item["question"],
                "options": item["options"],
                "answer_index": get_gold_idx(item),
            })

    rng.shuffle(selected)
    return selected, reserve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    ds_cfg = cfg["dataset"]
    subjects = list(ds_cfg["subjects"])
    opt_split = ds_cfg["option_split"]
    seed = int(ds_cfg["seed"])
    reserve_per_subj = int(ds_cfg.get("reserve_per_subject", 40))

    ds = load_dataset(ds_cfg["name"], split=ds_cfg["split"])
    rows = [dict(r) for r in ds]

    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = []
    if args.split in ("dev", "all"):
        targets.append(("dev", int(ds_cfg["dev_size"]), out_dir / "dev_50.jsonl", out_dir / "dev_reserve.jsonl", seed))
    if args.split in ("test", "all"):
        targets.append(("test", int(ds_cfg["test_size"]), out_dir / "test_100.jsonl", out_dir / "test_reserve.jsonl", seed + 1))

    for name, n_items, sel_path, res_path, split_seed in targets:
        selected, reserve = build_split(rows, subjects, n_items, opt_split, split_seed, reserve_per_subj)
        sel_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n", encoding="utf-8")
        res_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in reserve) + "\n", encoding="utf-8")
        print(f"[{name}] wrote {len(selected)} -> {sel_path}, {len(reserve)} -> {res_path}")


if __name__ == "__main__":
    main()