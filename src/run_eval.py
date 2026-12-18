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


def load_dotenv_if_present(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def extract_letter(text: str) -> str | None:
    matches = ANSWER_RE.findall(text)
    if matches:
        return matches[-1].upper()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    fallback = re.findall(r"\b([A-J])\b", lines[-1])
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


def load_done_ids(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    done: set[str] = set()
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            done.add(json.loads(line)["id"])
        except (json.JSONDecodeError, KeyError):
            continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Append and skip IDs already in output")
    parser.add_argument(
        "--skip-strong-baseline",
        action="store_true",
        help="Only call strong model when router escalates (saves credits during testing)",
    )
    parser.add_argument("--run-tag", default="", help="Optional label, e.g. anton or simon")
    args = parser.parse_args()

    load_dotenv_if_present()
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    system_prompt = Path("prompts/mcq_prompt.txt").read_text(encoding="utf-8").strip()

    api_cfg = cfg["api"]
    base_url = os.environ.get(api_cfg["base_url_env"])
    api_key = os.environ.get(api_cfg["api_key_env"])
    if not base_url or not api_key:
        raise RuntimeError(
            f"Missing {api_cfg['base_url_env']} or {api_cfg['api_key_env']}. "
            "Copy .env.example to .env and paste your personal student API key."
        )

    auth_header_env = api_cfg.get("auth_header_env", "SCHOOL_API_AUTH_HEADER")
    auth_header = os.environ.get(auth_header_env, "Authorization").strip()
    default_headers = {"api-key": api_key} if auth_header.lower() == "api-key" else None

    client = OpenAI(
        base_url=base_url,
        api_key=api_key,
        default_headers=default_headers,
        timeout=float(api_cfg.get("timeout_s", 60)),
    )

    data_path = Path("data/dev_50.jsonl" if args.split == "dev" else "data/test_100.jsonl")
    items = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit is not None:
        items = items[: args.limit]

    cheap_model = cfg["models"]["cheap"]
    strong_model = cfg["models"]["strong"]
    k = int(cfg["routing"]["k_samples"])
    t_cheap = float(cfg["routing"]["cheap_temperature"])
    t_strong = float(cfg["routing"]["strong_temperature"])
    max_tokens = int(cfg["routing"]["max_tokens"])

    suffix = f"_{args.run_tag}" if args.run_tag else ""
    out_path = Path(f"results/raw_logs_{args.split}{suffix}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = load_done_ids(out_path) if args.resume else set()
    mode = "a" if args.resume else "w"

    written = 0
    with out_path.open(mode, encoding="utf-8") as out_f:
        for item in items:
            if item["id"] in done_ids:
                continue

            user_prompt = format_prompt(item)
            gold = item["answer"]

            # 1. Cheap k-sample self-consistency (all calls billed)
            cheap_calls = [
                call_chat(client, cheap_model, system_prompt, user_prompt, t_cheap, max_tokens)
                for _ in range(k)
            ]
            parsed_cheap = [c["parsed"] for c in cheap_calls]
            unanimous = len(set(parsed_cheap)) == 1 and parsed_cheap[0] is not None
            escalated = not unanimous

            # 2. Strong call: either for router escalation, or always for paired baseline
            strong_call: dict[str, Any] | None = None
            if escalated or not args.skip_strong_baseline:
                strong_call = call_chat(
                    client, strong_model, system_prompt, user_prompt, t_strong, max_tokens
                )

            cheap_pred = parsed_cheap[0]
            router_pred = strong_call["parsed"] if (escalated and strong_call) else cheap_pred
            strong_pred = strong_call["parsed"] if strong_call else None

            record = {
                "id": item["id"],
                "subject": item["subject"],
                "run_tag": args.run_tag,
                "gold": gold,
                "cheap_calls": cheap_calls,
                "cheap_preds": parsed_cheap,
                "unanimous": unanimous,
                "escalated": escalated,
                "strong_call": strong_call,
                "predictions": {
                    "always_cheap_t0_proxy": cheap_pred,
                    "always_strong": strong_pred,
                    "router": router_pred,
                },
                "correct": {
                    "always_cheap_t0_proxy": cheap_pred == gold,
                    "always_strong": (strong_pred == gold) if strong_pred is not None else None,
                    "router": router_pred == gold,
                },
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            written += 1

    print(f"Wrote {written} new records (skipped {len(done_ids)}) to {out_path}")


if __name__ == "__main__":
    main()