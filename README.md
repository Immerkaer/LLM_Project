# When Should We Escalate? Testing a Model-Routing Decision Layer on Verifiable Tasks

**COMP 4901B: Large Language Models (Fall 2026)**

**Team:** Simon Strandgaard, Anton Immerkær Hansen

This repository implements and evaluates a self-consistency model-routing decision layer on verifiable multiple-choice questions (`TIGER-Lab/MMLU-Pro`), comparing:

1. **Always-Cheap baseline:** `gpt-4o-mini`
2. **Always-Strong baseline:** `gpt-4o`
3. **Router (`k=3` unanimous):** Query `gpt-4o-mini` $k=3$ times at $T=0.7$ and accept the answer only if all 3 sampled responses extract the same valid option letter; otherwise, escalate to `gpt-4o` at $T=0$.
4. **Matched Random baseline:** Randomly upgrades the same number of questions $M$ as the router (averaged over 1,000 draws).

## Project Structure

```text
.
├── README.md
├── requirements.txt
├── config.yaml               # Models, pricing, dataset split, routing & analysis params
├── .env.example              # Template for local API credentials (copy to .env)
├── .gitignore
├── scripts/                  # Helper shell scripts for setup and workflows
│   ├── setup.sh
│   ├── build_data.sh
│   ├── smoke_test.sh
│   ├── run_eval.sh
│   └── analyze.sh
├── prompts/
│   └── mcq_prompt.txt        # Exact system prompt template
├── data/
│   ├── dev_50.jsonl          # 50 stratified development questions (seed=42)
│   └── test_100.jsonl        # 100 stratified held-out test questions (seed=42)
├── src/
│   ├── build_dataset.py      # Downloads & stratifies MMLU-Pro into dev/test JSONL
│   ├── run_eval.py           # Runs API evaluation with caching/resume & token logging
│   ├── analyze.py            # Wilson CIs, paired bootstrap, McNemar, random baseline, 2x2 breakdown
│   └── plot_results.py       # Generates accuracy + routing breakdown figures
└── results/                  # Generated logs, tables, and plots (git-ignored)
```

## 1. Setup

### Create a virtual environment and install dependencies

Make the scripts executable once, then run `setup.sh` (each script uses `cd "$(dirname "$0")/.."` so it resolves the project root automatically):

```bash
chmod +x scripts/*.sh
./scripts/setup.sh
```

*(If `python3 -m venv .venv` fails on Ubuntu due to missing `ensurepip`, run `sudo apt update && sudo apt install -y python3-venv` first.)*

### Configure API credentials

`setup.sh` copies `.env.example` to `.env` if one does not already exist. Open `.env` and add your personal student API key and proxy URL:

```env
SCHOOL_API_BASE_URL=https://your-school-proxy.example.com/v1
SCHOOL_API_KEY=paste-your-personal-student-key-here
# Set to "api-key" (or another custom header) if the gateway expects that header instead of Authorization: Bearer
SCHOOL_API_AUTH_HEADER=Authorization
```

> **Security note:** `.env` is listed in `.gitignore`. Never commit API keys or include `.env` in your final submission archive.

## 2. Build the Dataset

Generate the stratified 50-question development set and 100-question held-out test set from `TIGER-Lab/MMLU-Pro` (`seed=42`):

```bash
./scripts/build_data.sh
```

Outputs:
- `data/dev_50.jsonl`
- `data/test_100.jsonl`

## Dataset Splits & Evaluation Protocol

Both splits are generated deterministically from `TIGER-Lab/MMLU-Pro` (`seed=42`):

- **`data/dev_50.jsonl` (50 items):** Pre-test verification and dry-run split. Because our routing rule (unanimous $k=3$ cheap samples at $T=0.7$, else escalate to the strong model at $T=0$) is fixed *a priori* in `config.yaml` with no learned weights or tuned thresholds, there is no automated hyperparameter tuning step over `dev`. Running a full paired `dev` evaluation is therefore optional under our monthly proxy credit cap; when used, it is strictly for checking API auth, regex parsing, and escalation rates—not for post-hoc rule selection.
- **`data/test_100.jsonl` (100 items):** Held-out reporting split. Code, prompts, and `config.yaml` are frozen prior to the final `test` run so all reported accuracy, confidence intervals, McNemar/bootstrap tests, and cost/escalation metrics remain free of test-set leakage.

## 3. Run Evaluation

### Smoke test on `dev` (saves credits)

Test your API key, prompt formatting, and regex extraction on 3 development questions without running the full `gpt-4o` baseline (writes `results/raw_logs_dev_smoke.jsonl`):

```bash
./scripts/smoke_test.sh
```

*(Optional: to check parsing and escalation rates across the full 50-item `dev` set without spending `gpt-4o` baseline credits, run `python src/run_eval.py --split dev --skip-strong-baseline`.)*

### Full paired run (`test`)

Run the full evaluation so all baselines (`always_cheap_t0_proxy`, `always_strong`, and `router`) are paired on the exact same questions. `run_eval.sh` already enables `--resume` so interrupted runs skip already completed IDs:

```bash
./scripts/run_eval.sh test
```

Raw outputs (every sampled response, extracted letter, token usage, and latency) are saved to `results/raw_logs_test.jsonl`.

If you want to keep a separate labeled run (for example, comparing two API keys or model pairs), pass an optional generic run tag to both `run_eval.sh` and `analyze.sh`:

```bash
./scripts/run_eval.sh test <run_tag>
./scripts/analyze.sh test <run_tag>
```

## 4. Analyze & View Results

### Compute metrics, uncertainty, and plots

```bash
./scripts/analyze.sh test
```

This prints and saves:
- `results/summary_test.csv` — Accuracy, 95% Wilson score confidence intervals, total USD, and cost-per-correct-answer for each method (including the matched random-upgrade baseline).
- `results/analysis_test.json` — Escalation rate, McNemar's test $p$-value, paired bootstrap 95% CIs (router vs. strong), and the 2x2 routing confusion matrix (useful upgrades, unnecessary upgrades, missed errors, and both-wrong cases).
- `results/overview_test.png` — Side-by-side accuracy (%) with 95% intervals and routing decision counts.

## 5. Reproducibility Notes

- All hyperparameters, model IDs, list-price assumptions, seeds (`42`), and decoding temperatures are stored in `config.yaml`.
- The exact system prompt is stored in `prompts/mcq_prompt.txt`.
- Every cheap model call (all $k=3$ self-consistency samples) is explicitly logged and included in the router's token and USD cost accounting.
- `src/run_eval.py` sets `max_retries=0` on the OpenAI client and owns retry/backoff inside `call_chat`, and logs `status` fields on content-filter blocks (`filtered_content_policy`, `filtered_content_policy_strong`). Filter or guard `None` entries in analysis if any items were blocked.
- Before zipping the code archive for submission, verify that `.env` and large raw caches are excluded.

## 6. Troubleshooting

Common errors encountered during setup, authentication, and evaluation runs:

### Missing `.venv` or wrong working directory (`No such file or directory`)
- **Symptoms:** `./scripts/build_data.sh: line 6: .venv/bin/activate: No such file or directory`, `python: can't open file '.../scripts/src/build_dataset.py'`, or `ERROR: Could not open requirements file: 'requirements.txt'`.
- **Cause:** Helper scripts in `scripts/` must resolve the repository root (`cd "$(dirname "$0")/.."`). If `setup.sh` ran from the wrong directory or exited early, `.venv` may be missing or misplaced.
- **Fix:** Confirm `cd "$(dirname "$0")/.."` is in all `scripts/*.sh` files, remove any stray `scripts/.venv` or `scripts/.env`, and re-run `./scripts/setup.sh` from the repo root (install `python3-venv` first on Ubuntu/Debian if needed).

### `401 AuthenticationError` / `Access denied due to missing subscription key`
- **Symptoms:** `openai.AuthenticationError: Error code: 401 - Access denied due to missing subscription key.` with `WWW-Authenticate: AzureApiManagementKey ... name="api-key",type="header"`.
- **Cause:** The gateway expects the subscription key in a custom header (such as `api-key`) rather than `Authorization: Bearer ...`, or `.env` has a blank/stale key, Windows `\r` line endings, or an un-exported shell variable.
- **Fix:** Set `SCHOOL_API_AUTH_HEADER=api-key` in `.env` (strip `\r` with `sed -i 's/\r$//' .env` if needed). `src/run_eval.py` forwards any non-`Authorization` header via `default_headers` and uses `api_key="unused"` in that mode. Verify with a quick `curl` probe before full runs.

### `429 RateLimitError` / `Service is temporarily overloaded`
- **Symptoms:** `openai.RateLimitError: Error code: 429 - Service is temporarily overloaded. Please retry later.` during `smoke_test.sh` or `run_eval.sh`.
- **Cause:** Transient gateway/upstream throttling during bursty $k$-sample calls or peak traffic.
- **Fix:** `call_chat` retries `429`, `5xx`, and timeouts with exponential backoff + jitter (up to 8 attempts, printing `[retry ...]` lines). If a run still stops, re-run `./scripts/run_eval.sh <split> [run_tag]`—it already passes `--resume` to skip completed IDs.

### `400 BadRequestError` (`ContentPolicyViolationError`)
- **Symptoms:** Azure OpenAI content-filter rejection on `gpt-4o-mini` or `gpt-4o` during `run_eval.sh`.
- **Cause:** Deterministic prompt/response filtering on specific MMLU-Pro items.
- **Fix:** `src/run_eval.py` catches content-policy `400`s per call instead of aborting: cheap-model blocks log `status: "filtered_content_policy"` with `None` predictions/correctness (skipped on `--resume`), and strong-model blocks log `status: "filtered_content_policy_strong"` with `strong_call: null` while preserving the cheap routing outcome. Report filtered counts alongside accuracy and coverage.

### Wrapper script argument shift (`argument --run-tag: expected one argument`)
- **Symptoms:** Running `./scripts/run_eval.sh test --resume` fails with an `argparse` error.
- **Cause:** `scripts/run_eval.sh` already appends `--resume` and maps `$2` to `--run-tag`.
- **Fix:** Run `./scripts/run_eval.sh test` (or `./scripts/run_eval.sh test <tag>`), or call `python src/run_eval.py ...` directly when passing extra flags.