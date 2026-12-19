from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
import yaml
from openai import APIStatusError, APITimeoutError, BadRequestError, OpenAI, RateLimitError

ANSWER_RE = re.compile(r"Final Answer:\s*\(?([A-J])\)?", re.IGNORECASE)
LETTERS = list("ABCDEFGHIJ")


def load_dotenv_if_present(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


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


def format_options(options: list[str], gold_idx: int, target_k: int, rng: random.Random) -> tuple[list[str], str, int]:
    if target_k == 10 or len(options) <= 4:
        return options, LETTERS[gold_idx], len(options)
    distractors = [i for i in range(len(options)) if i != gold_idx]
    picked = sorted([gold_idx] + rng.sample(distractors, k=3))
    new_opts = [options[i] for i in picked]
    return new_opts, LETTERS[picked.index(gold_idx)], 4


def is_content_policy_error(exc: BadRequestError) -> bool:
    msg = str(exc).lower()
    return (
        "contentpolicyviolationerror" in msg
        or "content management policy" in msg
        or "responsibleaipolicyviolation" in msg
    )


def call_chat(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    max_retries: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    for attempt in range(max_retries):
        try:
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
            choice = resp.choices[0]
            content = choice.message.content or ""
            usage = resp.usage
            return {
                "model": model,
                "temperature": temperature,
                "content": content,
                "parsed": extract_letter(content),
                "finish_reason": choice.finish_reason,
                "prompt_tokens": usage.prompt_tokens if usage else 0,
                "completion_tokens": usage.completion_tokens if usage else 0,
                "latency_s": latency_s,
            }
        except (RateLimitError, APITimeoutError) as exc:
            if attempt == max_retries - 1:
                raise
            delay = min(60.0, (2 ** attempt) * 1.5 + random.uniform(0.5, 2.0))
            print(f"[retry {attempt + 1}/{max_retries}] {model} {type(exc).__name__}; sleeping {delay:.1f}s", flush=True)
            time.sleep(delay)
        except APIStatusError as exc:
            if exc.status_code not in (429, 500, 502, 503, 504) or attempt == max_retries - 1:
                raise
            delay = min(60.0, (2 ** attempt) * 1.5 + random.uniform(0.5, 2.0))
            print(f"[retry {attempt + 1}/{max_retries}] {model} HTTP {exc.status_code}; sleeping {delay:.1f}s", flush=True)
            time.sleep(delay)


def load_done_ids(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    done: set[str] = set()
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if "id" in row:
                done.add(row["id"])
            if row.get("replaced_id"):
                done.add(row["replaced_id"])
        except (json.JSONDecodeError, KeyError):
            continue
    return done


def is_call_truncated(call: dict[str, Any] | None, cap: int) -> bool:
    if not isinstance(call, dict):
        return False
    if call.get("finish_reason") == "length":
        return True
    return int(call.get("completion_tokens", 0)) >= cap


def has_invalid_strong_truncation(record: dict[str, Any], strong_cap: int) -> tuple[bool, str | None]:
    strong_call = record.get("strong_call")
    if not isinstance(strong_call, dict):
        return False, None
    truncated = is_call_truncated(strong_call, strong_cap)
    parsed = strong_call.get("parsed")
    if truncated and parsed is None:
        return True, (
            f"strong_length_truncation: finish_reason={strong_call.get('finish_reason')}, "
            f"completion_tokens={strong_call.get('completion_tokens')}, parsed=None"
        )
    return False, None


def has_invalid_cheap_truncation(record: dict[str, Any], cheap_cap: int) -> tuple[bool, str | None]:
    cheap_calls = record.get("cheap_calls") or []
    if not cheap_calls:
        return False, None
    all_bad = all(
        is_call_truncated(c, cheap_cap) and c.get("parsed") is None
        for c in cheap_calls
        if isinstance(c, dict)
    )
    if all_bad:
        return True, f"cheap_length_truncation: all {len(cheap_calls)} calls truncated with parsed=None"
    return False, None

def validate_record_strict(
    record: dict[str, Any],
    cheap_cap: int,
    strong_cap: int,
) -> tuple[bool, str | None]:
    if record.get("status") != "ok":
        return False, f"status={record.get('status')}"

    cheap_calls = record.get("cheap_calls") or []
    if not cheap_calls:
        return False, "missing_cheap_calls"

    for idx, c in enumerate(cheap_calls):
        if not isinstance(c, dict):
            return False, f"invalid_cheap_call_{idx}"
        if is_call_truncated(c, cheap_cap):
            return False, f"cheap_truncation_idx_{idx}"
        if c.get("parsed") is None:
            return False, f"cheap_unparsed_idx_{idx}"

    strong_call = record.get("strong_call")
    if not isinstance(strong_call, dict):
        return False, "missing_strong_call"
    if is_call_truncated(strong_call, strong_cap):
        return False, "strong_truncation"
    if strong_call.get("parsed") is None:
        return False, "strong_unparsed"

    # Guard against escalations triggered by malformed/missing cheap outputs
    parsed_cheap = [c.get("parsed") for c in cheap_calls]
    unanimous = len(set(parsed_cheap)) == 1 and parsed_cheap[0] is not None
    if bool(record.get("escalated")) != (not unanimous):
        return False, "escalation_mismatch"

    return True, None


def pop_reserve_candidate(
    reserve_by_subj: dict[str, list[dict[str, Any]]],
    subject: str,
    option_bucket: str | None,
    used_ids: set[str],
    allow_cross_subject: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    pool = reserve_by_subj.get(subject) or []
    if option_bucket:
        for idx, cand in enumerate(pool):
            if cand.get("id") not in used_ids and cand.get("option_bucket") == option_bucket:
                used_ids.add(cand["id"])
                return pool.pop(idx), "same_subject_bucket"
    for idx, cand in enumerate(pool):
        if cand.get("id") not in used_ids:
            used_ids.add(cand["id"])
            return pool.pop(idx), "same_subject"

    if allow_cross_subject:
        for subj, subj_pool in reserve_by_subj.items():
            for idx, cand in enumerate(subj_pool):
                if cand.get("id") not in used_ids:
                    used_ids.add(cand["id"])
                    return subj_pool.pop(idx), f"cross_subject:{subj}"

    return None, "exhausted"


def evaluate_item(
    client: OpenAI,
    item: dict[str, Any],
    system_prompt: str,
    cheap_model: str,
    strong_model: str,
    k: int,
    t_cheap: float,
    t_strong: float,
    max_tokens_cheap: int,
    max_tokens_strong: int,
    skip_strong_baseline: bool,
    run_tag: str,
    replaced_id: str | None = None,
) -> tuple[dict[str, Any], str | None]:
    user_prompt = format_prompt(item)
    gold = item["answer"]

    cheap_calls: list[dict[str, Any]] = []
    for _ in range(k):
        try:
            max_parse_rerolls = 2
            call = call_chat(client, cheap_model, system_prompt, user_prompt, t_cheap, max_tokens_cheap)
            rerolls = 0
            while call["parsed"] is None and call.get("finish_reason") != "length" and rerolls < max_parse_rerolls:
                rerolls += 1
                call = call_chat(client, cheap_model, system_prompt, user_prompt, t_cheap, max_tokens_cheap)
            cheap_calls.append(call)
        except BadRequestError as exc:
            if is_content_policy_error(exc):
                return (
                    {
                        "id": item["id"],
                        "subject": item["subject"],
                        "option_bucket": item.get("option_bucket", "ten"),
                        "num_options": item.get("num_options", len(item["options"])),
                        "replaced_id": replaced_id,
                        "run_tag": run_tag,
                        "gold": gold,
                        "status": "filtered_content_policy",
                        "error": str(exc),
                    },
                    str(exc),
                )
            raise

    parsed_cheap = [c["parsed"] for c in cheap_calls]
    unanimous = len(set(parsed_cheap)) == 1 and parsed_cheap[0] is not None
    escalated = not unanimous

    strong_call: dict[str, Any] | None = None
    strong_filtered = False
    if escalated or not skip_strong_baseline:
        try:
            strong_call = call_chat(client, strong_model, system_prompt, user_prompt, t_strong, max_tokens_strong)
        except BadRequestError as exc:
            if is_content_policy_error(exc):
                strong_filtered = True
            else:
                raise

    cheap_pred = parsed_cheap[0]
    strong_pred = strong_call["parsed"] if strong_call else None
    router_pred = strong_pred if (escalated and strong_pred is not None) else cheap_pred

    record = {
        "id": item["id"],
        "subject": item["subject"],
        "option_bucket": item.get("option_bucket", "ten"),
        "num_options": item.get("num_options", len(item["options"])),
        "replaced_id": replaced_id,
        "run_tag": run_tag,
        "gold": gold,
        "status": "filtered_content_policy_strong" if strong_filtered else "ok",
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

    bad_strong, trunc_err = has_invalid_strong_truncation(record, max_tokens_strong)
    if bad_strong:
        record["status"] = "filtered_length_truncation"
        record["error"] = trunc_err
        return record, trunc_err

    bad_cheap, cheap_err = has_invalid_cheap_truncation(record, max_tokens_cheap)
    if bad_cheap:
        record["status"] = "filtered_length_truncation"
        record["error"] = cheap_err
        return record, cheap_err

    return record, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-strong-baseline", action="store_true")
    parser.add_argument("--run-tag", default="")
    args = parser.parse_args()

    load_dotenv_if_present()
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    system_prompt = Path("prompts/mcq_prompt.txt").read_text(encoding="utf-8").strip()

    api_cfg = cfg["api"]
    base_url = os.environ.get(api_cfg["base_url_env"])
    api_key = os.environ.get(api_cfg["api_key_env"])
    if not base_url or not api_key:
        raise RuntimeError(f"Missing {api_cfg['base_url_env']} or {api_cfg['api_key_env']}.")

    auth_header = os.environ.get(api_cfg.get("auth_header_env", "SCHOOL_API_AUTH_HEADER"), "Authorization").strip()
    default_headers = {auth_header: api_key} if auth_header.lower() != "authorization" else None
    client = OpenAI(
        base_url=base_url,
        api_key="unused" if default_headers else api_key,
        default_headers=default_headers,
        timeout=float(api_cfg.get("timeout_s", 60)),
        max_retries=0,
    )

    data_path = Path("data/dev_50.jsonl" if args.split == "dev" else "data/test_100.jsonl")
    items = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit is not None:
        items = items[: args.limit]

    reserve_path = Path("data/dev_reserve.jsonl" if args.split == "dev" else "data/test_reserve.jsonl")
    reserve_by_subj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if reserve_path.exists():
        for line in reserve_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                reserve_by_subj[row["subject"]].append(row)

    routing = cfg["routing"]
    max_tokens_cheap = int(routing.get("max_tokens_cheap", routing.get("max_tokens", 1536)))
    max_tokens_strong = int(routing.get("max_tokens_strong", routing.get("max_tokens", 1536)))
    max_backfill = int(cfg.get("eval", {}).get("max_backfill_per_question", 5))
    rng = random.Random(int(cfg.get("dataset", {}).get("seed", 42)))

    suffix = f"_{args.run_tag}" if args.run_tag else ""
    out_path = Path(f"results/raw_logs_{args.split}{suffix}.jsonl")
    audit_path = Path(f"results/filtered_audit_{args.split}{suffix}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = load_done_ids(out_path) if args.resume else set()
    used_ids: set[str] = set(done_ids) | {it["id"] for it in items}
    mode = "a" if args.resume else "w"
    written = 0

    with out_path.open(mode, encoding="utf-8") as out_f, audit_path.open(mode, encoding="utf-8") as audit_f:
        for item in items:
            if item["id"] in done_ids:
                continue

            current_item = item
            replaced_id: str | None = None
            attempts = 0

            while True:
                record, err = evaluate_item(
                    client=client,
                    item=current_item,
                    system_prompt=system_prompt,
                    cheap_model=cfg["models"]["cheap"],
                    strong_model=cfg["models"]["strong"],
                    k=int(routing["k_samples"]),
                    t_cheap=float(routing["cheap_temperature"]),
                    t_strong=float(routing["strong_temperature"]),
                    max_tokens_cheap=max_tokens_cheap,
                    max_tokens_strong=max_tokens_strong,
                    skip_strong_baseline=args.skip_strong_baseline,
                    run_tag=args.run_tag,
                    replaced_id=replaced_id,
                )

                is_valid, invalid_reason = validate_record_strict(
                    record,
                    cheap_cap=max_tokens_cheap,
                    strong_cap=max_tokens_strong,
                )
                if err is None and is_valid:
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_f.flush()
                    written += 1
                    print(f"[{args.split}] {len(done_ids) + written}/{len(items)} done (id={record['id']}, esc={record.get('escalated')})", flush=True)
                    break

                reason = err or invalid_reason or "invalid_record"
                audit_f.write(
                    json.dumps({
                        "id": current_item["id"],
                        "subject": current_item["subject"],
                        "option_bucket": current_item.get("option_bucket"),
                        "reason": reason,
                        "error": reason,
                    })
                    + "\n"
                )
                audit_f.flush()

                attempts += 1
                cand, replace_scope = pop_reserve_candidate(
                    reserve_by_subj,
                    item["subject"],
                    item.get("option_bucket"),
                    used_ids,
                )
                if attempts > max_backfill or cand is None:
                    record["status"] = "filtered_exhausted"
                    record["replace_scope"] = replace_scope
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_f.flush()
                    written += 1
                    print(f"[{args.split}] {len(done_ids) + written}/{len(items)} done (id={record['id']}, backfill_exhausted)", flush=True)
                    break

                replaced_id = replaced_id or item["id"]
                target_k = 4 if item.get("option_bucket") == "four" else 10
                opts, gold_letter, n_opts = format_options(cand["options"], int(cand["answer_index"]), target_k, rng)
                current_item = {
                    "id": cand["id"],
                    "subject": cand["subject"],
                    "question": cand["question"],
                    "options": opts,
                    "num_options": n_opts,
                    "option_bucket": item.get("option_bucket", "ten"),
                    "answer": gold_letter,
                    "replace_scope": replace_scope,
                }

    print(f"Wrote {written} new records (skipped {len(done_ids)}) to {out_path}")


if __name__ == "__main__":
    main()