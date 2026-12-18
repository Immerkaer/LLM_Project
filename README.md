# When Should We Escalate? Testing a Model-Routing Decision Layer on Verifiable Tasks

**COMP 4901B: Large Language Models (Fall 2026)**  
**Team:** Simon Strandgaard, Anton Immerkær Hansen

This repository implements and evaluates a self-consistency model-routing decision layer on verifiable multiple-choice questions (`TIGER-Lab/MMLU-Pro`), comparing:
1. **Always-Cheap baseline:** `gpt-4o-mini`
2. **Always-Strong baseline:** `gpt-4o`
3. **Router (`k=3` unanimous):** Query `gpt-4o-mini` $k=3$ times at $T=0.7$ and accept the answer only if all 3 sampled responses extract the same valid option letter; otherwise, escalate to `gpt-4o` at $T=0$.
4. **Matched Random baseline:** Randomly upgrades the same number of questions $M$ as the router (averaged over 1,000 draws).

---

## Project Structure

```text
.
├── README.md
├── requirements.txt
├── config.yaml               # Models, pricing, dataset split, routing & analysis params
├── .env.example              # Template for local API credentials (copy to .env)
├── .gitignore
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

---

## 1. Setup

### Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*(If `python3 -m venv .venv` fails on Ubuntu due to missing `ensurepip`, run `sudo apt update && sudo apt install -y python3-venv` first.)*

### Configure API credentials
Copy the example environment file and add your personal student API key and proxy URL:
```bash
cp .env.example .env
```
Edit `.env`:
```dotenv
SCHOOL_API_BASE_URL=https://your-school-proxy.example.com/v1
SCHOOL_API_KEY=paste-your-personal-student-key-here
# Set to "api-key" if the gateway expects that header instead of Authorization: Bearer
SCHOOL_API_AUTH_HEADER=Authorization
```
> **Security note:** `.env` is listed in `.gitignore`. Never commit API keys or include `.env` in your final submission archive.

---

## 2. Build the Dataset

Generate the stratified 50-question development set and 100-question held-out test set from `TIGER-Lab/MMLU-Pro` (`seed=42`):
```bash
python src/build_dataset.py
```
Outputs:
- `data/dev_50.jsonl`
- `data/test_100.jsonl`

---

## 3. Run Evaluation

### Smoke test (saves credits)
Test your API key, prompt formatting, and regex extraction on 3 development questions without running the full `gpt-4o` baseline:
```bash
python src/run_eval.py --split dev --limit 3 --skip-strong-baseline --run-tag anton
```

### Full paired run (dev or test)
Run the full evaluation so all baselines (`always_cheap_t0_proxy`, `always_strong`, and `router`) are paired on the exact same questions. Use `--resume` so interrupted runs skip already completed IDs:
```bash
python src/run_eval.py --split dev --resume --run-tag anton
python src/run_eval.py --split test --resume --run-tag anton
```

Raw outputs (every sampled response, extracted letter, token usage, and latency) are saved to `results/raw_logs_<split>[_<run-tag>].jsonl`.

> **Note:** If you ran with `--run-tag`, copy or merge your log file to `results/raw_logs_test.jsonl` (or `results/raw_logs_dev.jsonl`) before running `analyze.py`:
> ```bash
> cp results/raw_logs_test_anton.jsonl results/raw_logs_test.jsonl
> ```

---

## 4. Analyze & View Results

### Compute metrics, uncertainty, and error breakdown
```bash
python src/analyze.py --split test
```
This prints and saves:
- `results/summary_test.csv` — Accuracy, 95% Wilson score confidence intervals, total USD, and cost-per-correct-answer for each method (including the matched random-upgrade baseline).
- `results/analysis_test.json` — Escalation rate, McNemar's test $p$-value, paired bootstrap 95% CIs (router vs. strong), and the 2×2 routing confusion matrix (useful upgrades, unnecessary upgrades, missed errors, and both-wrong cases).

### Generate plots
```bash
python src/plot_results.py --split test
```
Saves `results/overview_test.png` with:
- **Left:** Accuracy (%) with 95% intervals across all methods.
- **Right:** Routing decision breakdown (useful upgrades, unnecessary upgrades, missed errors, and both-wrong escalations).

---

## 5. Reproducibility Notes

- All hyperparameters, model IDs, list-price assumptions, seeds (`42`), and decoding temperatures are stored in `config.yaml`.
- The exact system prompt is stored in `prompts/mcq_prompt.txt`.
- Every cheap model call (all $k=3$ self-consistency samples) is explicitly logged and included in the router's token and USD cost accounting.
- Before zipping the code archive for submission, verify that `.env` and large raw caches are excluded.