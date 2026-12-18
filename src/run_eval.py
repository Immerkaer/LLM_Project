from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any
import yaml
from openai import OpenAI

ANSWER_RE = re.compile(r"Final Answer:\s*\(?([A-J])\)?", re.IGNORECASE)


def extract_letter(text: str) -> str | None:
    matches = ANSWER_RE.findall(text)
    if matches:
        return matches[-1].upper()
    fallback = re.findall(r"\b([A-J])\b", text.strip().splitlines()[-1] if text.strip() else "")
    return fallback[-1].upper() if fallback else None


def format_prompt(item: dict[str, Any]) -> str:
    opts = "\n".join(f"{chr(ord('A') + i)}. {opt}" for i, opt in enumerate(item["options"]))
    return f"Question: {item['question']}\n\nOptions:\n{opts}"


def call_chat(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    latency_s = time.perf_counter() - t0
    content = resp.choices[0].message.content or ""
    usage = resp.usage
    return {
        "model": model,
        "temperature": temperature,
        "content": content,
        "parsed": extract_letter(content),
        "prompt_tokens": usage.prompt_tokens if usage else 0,
        "completion_tokens": usage.completion_tokens if usage else 0,
        "latency_s": latency_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("config.yaml").read_text())
    system_prompt = Path("prompts/mcq_prompt.txt").read_text().strip()

    base_url = os.environ.get(cfg["api"]["base_url_env"])
    api_key = os.environ.get(cfg["api"]["api_key_env"])
    if not base_url or not api_key:
        raise RuntimeError(
            f"Set {cfg['api']['base_url_env']} and {cfg['api']['api_key_env']} before running."
        )

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=cfg["api"]["timeout_s"])

    data_path = Path("data/dev_50.jsonl" if args.split == "dev" else "data/test_100.jsonl")
    items = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
    if args.limit is not None:
        items = items[: args.limit]

    cheap_model = cfg["models"]["cheap"]
    strong_model = cfg["models"]["strong"]
    k = int(cfg["routing"]["k_samples"])
    t_cheap = float(cfg["routing"]["cheap_temperature"])
    t_strong = float(cfg["routing"]["strong_temperature"])
    max_tokens = int(cfg["routing"]["max_tokens"])

    out_path = Path(f"results/raw_logs_{args.split}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as out_f:
        for item in items:
            user_prompt = format_prompt(item)
            gold = item["answer"]

            # 1. Cheap k-sample self-consistency (all calls billed)
            cheap_calls = [
                call_chat(client, cheap_model, system_prompt, user_prompt, t_cheap, max_tokens)
                for _ in range(k)
            ]
            parsed_cheap = [c["parsed"] for c in cheap_calls]
            unanimous = (
                len(set(parsed_cheap)) == 1
                and parsed_cheap[0] is not None
            )

            # 2. Strong baseline (always run for controlled comparison, but tracked separately from router)
            strong_call = call_chat(client, strong_model, system_prompt, user_prompt, t_strong, max_tokens)

            # 3. Router decision: escalate iff cheap k-samples are not unanimous/valid
            escalated = not unanimous
            router_pred = strong_call["parsed"] if escalated else parsed_cheap[0]

            # Cheap-only baseline uses first sample (or swap to majority vote in analyze.py)
            cheap_pred = parsed_cheap[0]

            record = {
                "id": item["id"],
                "subject": item["subject"],
                "gold": gold,
                "cheap_calls": cheap_calls,
                "cheap_preds": parsed_cheap,
                "unanimous": unanimous,
                "escalated": escalated,
                "strong_call": strong_call,
                "predictions": {
                    "always_cheap_t0_proxy": cheap_pred,
                    "always_strong": strong_call["parsed"],
                    "router": router_pred,
                },
                "correct": {
                    "always_cheap_t0_proxy": cheap_pred == gold,
                    "always_strong": strong_call["parsed"] == gold,
                    "router": router_pred == gold,
                },
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()

    print(f"Saved {len(items)} records to {out_path}")


if __name__ == "__main__":
    main()