# JumpStart Your Policy Learning with Lessons from 160,000 Training Runs

Nabil Omi, Eric Bae, Chung Yik Edward Yeung, Siddhartha Sen, Ali Farhadi

[**Paper (arXiv)**](https://arxiv.org/abs/2609.13730) · [**Project page**](https://jumpstart.cs.washington.edu) · [**OpenReview**](https://openreview.net/forum?id=1O4mp1Q5FY)

> **Accepted to the NeurIPS 2026 main track (poster).** The [arXiv version](https://arxiv.org/abs/2609.13730)
> is the most up-to-date version of the paper.

JumpStart trains and evaluates offline RL and imitation-learning algorithms on any compatible
[Minari](https://minari.farama.org/) dataset (D4RL, MuJoCo, Atari, MetaWorld, MiniGrid, …) through a
single command-line entry point, plus tooling for large-scale hyperparameter search.

## Quick start

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/). PyTorch is installed from the CUDA 12.8 wheel index.

```bash
git clone https://github.com/RAIVNLab/jumpstart.git
cd jumpstart
uv sync

# List algorithms and the action spaces they support
uv run jumpstart --list-algorithms

# Train BC on a Minari dataset (downloaded automatically) and evaluate in the environment
uv run jumpstart --algorithm bc --dataset D4RL/pen/human-v2 --device cuda --epochs 5

# Show the algorithm-specific options for a trainer
uv run jumpstart --algorithm iql --trainer-help
```

`main.py` checks that the dataset's action space (continuous `Box` / discrete `Discrete`) is supported by
the chosen algorithm, then forwards every unrecognized flag to that trainer (for example `--seed`,
`--eval-episodes`, `--save-model-path`, `--wandb`). Do not pass `--env` / `--env-type`; they are set
from `--dataset`.

To smoke-test every algorithm on a few datasets with short budgets:

```bash
bash scripts/train_eval_suite.sh   # writes results/train_eval_suite.csv
```

## Algorithms

| Name        | Algorithm                          | Action spaces        |
| ----------- | ---------------------------------- | -------------------- |
| `bc`        | Behavior cloning                   | continuous, discrete |
| `bcp`       | Percentile-filtered BC (`--train-percentile`) | continuous, discrete |
| `bcq`       | BCQ                                | continuous, discrete |
| `cql`       | CQL                                | continuous, discrete |
| `dt`        | Decision Transformer               | continuous, discrete |
| `iql`       | IQL                                | continuous           |
| `rebrac`    | ReBRAC                             | continuous           |
| `act`       | Action Chunking Transformer        | continuous           |
| `diffusion` | Diffusion Policy                   | continuous           |
| `vqbet`     | VQ-BeT                             | continuous           |

## Repository layout

| Path | What's there |
| ---- | ------------ |
| `main.py` | CLI entry point (`jumpstart`): algorithm registry, dataset/action-space checks, dispatch to trainers. |
| `jumpstart/training/train_*.py` | One trainer per algorithm. Each exposes a `*_train(...)` function whose arguments are the CLI flags. |
| `jumpstart/training/utils/` | Shared training code: model/optimizer factory, replay buffers, Atari wrappers, learning curves. |
| `jumpstart/algorithms/` | Implementations not provided by d3rlpy (ACT, Diffusion Policy, VQ-BeT). |
| `jumpstart/utils/` | Minari → d3rlpy data conversion, env recovery/inference, evaluation, LR schedulers, dataset stats. |
| `jumpstart/hyperparam/` | Hyperparameter search: `tuner_ranges.py` (search spaces per algorithm), `ray_tuner.py` (Ray Tune with random / Optuna / HyperOpt / BayesOpt), `tune_random_yaml.py` (generate random configs as YAML/txt for batch jobs). |
| `scripts/` | Reproduction and evaluation scripts (see below). |
| `metadata/` | Dataset-group metadata for each Minari namespace and expert-return overrides used for normalization. |
| `configs/` | Dataset lists used by scripts (e.g. `continuous_envs.txt`). |

We use a fork of [d3rlpy](https://github.com/omi-n/d3rlpy) as the core offline RL library; `uv sync` installs it.

## Hyperparameter search

```bash
uv run python -m jumpstart.hyperparam.ray_tuner \
  --algorithm cql --env mujoco/hopper/medium-v0 --search-alg optuna --num-samples 100
```

## Reproducing results with released trials

All trial results are stored in a SQLite database (`all_results.db`) hosted in the
`omi-n/jumpstart-models` Hugging Face bucket, alongside trained models. The scripts below download it
automatically if `--db` is not given.

```bash
# Mean of the top 25% of trial scores for an algorithm/dataset
uv run python scripts/query_db.py --db all_results.db --algorithm bc --dataset mujoco/hopper/medium-v0

# Pick the 95th-percentile hyperparameters from the DB and retrain with seeds 0–4
uv run python scripts/train_p95.py --algorithms bc bcp --env-file configs/continuous_envs.txt

# Download a saved .d3 model from the bucket and evaluate it locally
uv run python scripts/eval_hf.py hf://buckets/omi-n/jumpstart-models/<path>/model.d3 \
  --dataset mujoco/hopper/medium-v0
```

Outputs go to `results/` (git-ignored).

## Citation

```bibtex
@misc{omi2026jumpstartpolicylearninglessons,
      title={JumpStart Your Policy Learning with Lessons from 160,000 Training Runs}, 
      author={Nabil Omi and Eric Bae and Chung Yik Edward Yeung and Siddhartha Sen and Ali Farhadi},
      year={2026},
      eprint={2609.13730},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2609.13730}, 
}
```
