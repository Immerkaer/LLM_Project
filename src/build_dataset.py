from __future__ import annotations

import json
import random
from pathlib import Path
import yaml
from datasets import load_dataset


def normalize_subject(raw: str) -> str:
    s = raw.strip().lower()
    if "math" in s:
        return "math"
    if "phys" in s or "chem" in s or "bio" in s or "sci" in s:
        return "physics"
    if "hist" in s:
        return "history"
    if "geo" in s:
        return "geography"
    return s


def main() -> None:
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    ds_cfg = cfg["dataset"]
    rng = random.Random(ds_cfg["seed"])

    ds = load_dataset(ds_cfg["name"], split=ds_cfg["split"])
    target_subjects = set(ds_cfg["subjects"])

    by_subj: dict[str, list[dict]] = {k: [] for k in target_subjects}
    for i, row in enumerate(ds):
        subj = normalize_subject(str(row.get("category", "")))
        if subj not in by_subj:
            continue
        options = list(row["options"])
        answer_idx = int(row["answer_index"])
        answer_letter = chr(ord("A") + answer_idx)
        by_subj[subj].append(
            {
                "id": f"{subj}_{i}",
                "subject": subj,
                "question": row["question"].strip(),
                "options": options,
                "answer": answer_letter,
            }
        )

    total_needed = ds_cfg["dev_size"] + ds_cfg["test_size"]
    per_subj = total_needed // len(target_subjects)

    selected: list[dict] = []
    for subj in sorted(target_subjects):
        pool = by_subj[subj]
        rng.shuffle(pool)
        selected.extend(pool[:per_subj])

    # Top up if any subject bucket had fewer items than per_subj
    if len(selected) < total_needed:
        seen = {x["id"] for x in selected}
        leftovers = [
            x for subj in sorted(target_subjects) for x in by_subj[subj] if x["id"] not in seen
        ]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: total_needed - len(selected)])

    rng.shuffle(selected)
    dev_items = selected[: ds_cfg["dev_size"]]
    test_items = selected[ds_cfg["dev_size"] : ds_cfg["dev_size"] + ds_cfg["test_size"]]

    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)

    for path, items in [(out_dir / "dev_50.jsonl", dev_items), (out_dir / "test_100.jsonl", test_items)]:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Wrote {len(dev_items)} dev and {len(test_items)} test items.")


if __name__ == "__main__":
    main()