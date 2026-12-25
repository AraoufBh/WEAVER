"""README.md with its results table, written from the result files. Usage: python make_readme.py"""
import json, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); J = lambda n: json.load(open(os.path.join(ROOT, "results", n)))
M, U, T, m = J("main_salt0.json")["summary"], J("untouched_longrca.json")["summary"], J("untouched_tau.json")["summary"], {k: v["text"].replace("$", "").replace("-", "\u2212") for k, v in J("macros.json").items()}
A = J("added_scores.json") if os.path.exists(os.path.join(ROOT, "results", "added_scores.json")) else {}
names = [("constant", "Constant (shares of the training runs)"), ("position", "Position only"), ("lightgbm", "LightGBM per call"), ("flat", "Network without relations"), ("gru", "Recurrent network"), ("transformer", "Transformer"), ("gcn", "Graph convolution, AFANet style"), ("weaver", "WEAVER")]
new = lambda S, key, k: f"{S[k]['mean']['crps']:.3f}" if k in S else f"{A[k][key]['score']:.3f}*" if k in A else "n/a"
rows = "\n".join(f"| {t} | {M[k]['captain']['crps']:.3f} | {M[k]['magentic']['crps']:.3f} | {M[k]['trail-gai']['crps']:.3f} | {M[k]['mean']['crps']:.3f} | {new(U, 'LongRCA Bench', k)} | {new(T, 'tau-bench', k)} |" for k, t in names if k in M)
star = "\n\n\\* Added after the scores of the other models on these runs were known; configurations chosen on the training runs only." if A else ""
open(os.path.join(ROOT, "README.md"), "w", encoding="utf-8").write(f"""# WEAVER

Code of the article "WEAVER: Wasted-Energy Attribution via Execution-Graph Representations in LLM Multi-Agent Systems" by Abderaouf Bahi.

A multi-agent run has failed. How much of its energy was spent after the error that decided the failure, which agents spent it, and how sure is the estimate? This repository turns raw logs into LLM calls and token counts, applies published energy costs, bounds the share for unknown costs, and estimates the share for runs that nobody has annotated.

**Read this first.** The energy is estimated from token counts with published costs. Nothing was measured. The estimate describes a run that is over; it does not say what stopping the run would have saved.

## Results

Energy score (CRPS of the share of energy after the error, in shares of the energy of a run, lower is better). The first four columns come from nested cross-validation. The last two come from frozen models that were applied once to runs that played no part in their design.

| Model | CaptainAgent | Magentic-One | TRAIL | Mean | LongRCA Bench (1,140 runs) | tau-bench (29 runs) |
|---|---|---|---|---|---|---|
{rows}{star}

WEAVER minus position only: {m['MainPosition']} (95% interval {m['MainPositionLo']} to {m['MainPositionHi']}). WEAVER minus LightGBM: {m['MainBoost']} ({m['MainBoostLo']} to {m['MainBoostHi']}). A small Transformer, a graph convolution and the network without relations are as good as WEAVER, so message passing between calls brings no gain that these data can prove. Two teams of annotators differ by {m['TeamDiff']} on the share of the same run; the error of WEAVER on these runs is {m['TeamWeaver']}.

## Quick start

```bash
pip install -r requirements.txt            # Python 3.13, CPU is enough
python -m pytest -q tests                  # tests on real logs are skipped until the logs are there
python scripts/smoke.py                    # about one minute, needs no log
python -m weaver.cli examples/example_log.json
```

or `docker build -t weaver . && docker run --rm weaver`.

### Your own log

```bash
python -m weaver.cli my_log.json           # add --json for a machine-readable result, --cost to change the scenario
```

The simplest format is a list of calls:

```json
{{"question": "the task", "calls": [{{"agent": "Planner", "text": "...", "prompt_tokens": 420, "completion_tokens": 96, "cached_tokens": 0, "tool_output": "..."}}]}}
```

`cached_tokens`, `tool_output` and `requests` (number of LLM requests behind one entry) are optional. JSON files of Who&When and LongRCA Bench are read as they are (`--system swe_bench_pro`, `travelplanner`, ... for the latter). For another system, write a call model: a function that says which records are LLM calls and what their prompts contained. `weaver/data.py` and `weaver/longrca.py` hold eight examples. The models were trained on failures of CaptainAgent and Magentic-One, and their intervals are too narrow on other systems.

## Reproduce the article

1. `scripts/rebuild.sh` rebuilds the scores, tables, plot data and figures from the saved predictions. The logs are not needed; compiling the figures needs TeX Live 2023 or later with `texlive-publishers`, `texlive-fonts-extra` and `texlive-science`.
2. To train again, fetch the logs from their providers with `scripts/get_data.sh <data folder>`, then run, in this order (several hours on two cores):

```bash
D=<data folder>
python scripts/measure.py $D; python scripts/measure.py $D longrca                  # measurement, no model
for c in main trail; do python scripts/run_cv.py $D $c 0 weaver flat flat_nocontent position lightgbm ridge quantile gcn gru transformer; done
python scripts/freeze.py $D                                                         # configurations and weights in models/
python scripts/untouched.py $D tau; python scripts/untouched.py $D longrca
python scripts/added.py $D gcn transformer gru                                       # baselines added to the tests on new systems
python scripts/run_cv.py $D longrca 0 weaver flat flat_nocontent position lightgbm
for c in main trail; do python scripts/ablation.py $D $c; python scripts/conformal.py $D $c 10 weaver flat flat_nocontent position lightgbm ridge quantile gcn gru transformer constant first second middle last uniform; done
python scripts/ablation.py $D longrca 3; python scripts/transfer.py $D who; python scripts/transfer.py $D longrca; python scripts/stepfinder.py $D
for s in 1 2 3 4 5; do for c in main trail; do python scripts/run_cv.py $D $c $s weaver flat position lightgbm; done; done
python scripts/evaluate.py $D; python scripts/sensitivity.py $D; python scripts/explain.py $D; python scripts/score_secondary.py $D; python scripts/cost.py $D
scripts/rebuild.sh $D
```

Seeds are fixed. Results can still differ in the last digits between processors.

## What is here

| Path | Content |
|---|---|
| `weaver/` | call models, energy accounting, features, networks, metrics, statistics, command line |
| `scripts/` | one script per experiment, table and figure |
| `models/` | frozen weights of WEAVER and three baselines; words are stored as hashes |
| `data/features/` | features, token counts, marked calls and folds of all runs; tasks appear as hashes, no text |
| `results/` | predictions, scores, and `macros.json`, which names the source of every value in the article |
| `paper/build/` | LaTeX tables, TikZ and pgfplots sources of the figures, plot data |
| `PLAN.md`, `DECISIONS.md` | analysis plan written before training, and every later decision |

## Data

The logs are not included. GAIA asks that its questions and answers are not shared again in crawlable form, so tasks appear only as hashes. Sources: [Who&When](https://github.com/ag2ai/Agents_Failure_Attribution) (MIT), [TRAIL](https://github.com/patronus-ai/trail-benchmark) (MIT), [AgentRx](https://github.com/microsoft/AgentRx) (MIT), [StepFinder](https://github.com/taiyu-zhu/StepFinder) (MIT), [LongRCA Bench](https://huggingface.co/datasets/CLoud5-real/longrca-bench) (its page names no license; ask its authors before you share derived data).

## License and citation

MIT, see `LICENSE`. To cite, see `CITATION.cff`.
"""); print("README.md written")
