# Analysis scripts

These are the scripts behind the results of the [paper](../paper/paper.md). Appendix D of the paper maps every table and figure to its script and to its result table; this page says what each folder holds. The scripts of the [second paper](../paper/riichilab/paper.md), on the strength of the programs of RiichiLab, are in [`riichilab/`](riichilab/) with [their own guide](riichilab/README.md).

The scripts read and write their data under `~/riichiskill/` (replay caches, correction tables, intermediate results) and write the aggregate tables in [`../results/`](../results/). The scripts of the first paper start from records already replayed into caches: the readers of the raw archives are specific to how the records were obtained and are not part of the repository, and neither are the per-decision network of the decision layer and the account catalogue (see the [README](../README.md)). Within a folder, numbered scripts run in the order of their numbers; the shell scripts set up the environment and run a step or a chain of steps.

| Folder | What it does | Paper |
|---|---|---|
| [`toy/`](toy/) | Exhaustive toy game: exactness of the correction, planted errors, stopping | Sections 6.2, 7.3 |
| [`replay/`](replay/) | Checks of the replay engine and of its chance-node tables | Section 7.1 |
| [`scoring/`](scoring/) | Recomputation of payments and hand transitions | Section 7.1 |
| [`wall/`](wall/) | Monte Carlo reference for the whole-wall uniformity tests | Section 7.2 |
| [`ms/replay/`](ms/replay/) | Calibration checks on the replay caches | Section 7.2 |
| [`luck2/`](luck2/) | Value networks of the correction on Tenhou: sample pools, training, application, variance statistics | Sections 4.11, 7.4 |
| [`ms/luck/`](ms/luck/) | The correction on Mahjong Soul complete logs: fine-tuning and cross-fitting | Sections 4.11, 7.4 |
| [`ms/luck5/`](ms/luck5/) | The correction on old-format Jade Room logs | Sections 4.11, 7.4 |
| [`val/`](val/) | Shares of the correction by node category, and observable luck | Section 7.4 |
| [`final/`](final/) | Final scores of old-format logs reconstructed from the recorded actions, the analyses re-estimated on them, and the permutation reference for the unpredictability tests | Sections 4.12, 7.4, 7.5 |
| [`acc/`](acc/) | Tenhou account level: reliability, pre-game unpredictability, Theorem 6, out-of-time prediction; synthetic accounts; dan boundaries and scoring rules | Sections 7.5–7.7, 7.10 |
| [`sim/`](sim/) | Resampling simulator: calibration, stopping, inflation at the top of ranked lists | Sections 6.3, 7.6 |
| [`rep/`](rep/) | Simulated league with known true levels | Section 7.7 |
| [`ms/ind/`](ms/ind/) | Account-level inference for Mahjong Soul, the four-part report (`evaluate_account3.py`), and its rebuild on final scores | Sections 5.3–5.8, 7.8 |
| [`closeout/`](closeout/) | Games needed in a fixed group of players | Section 7.8 |
| [`checks/`](checks/) | Independent checks and re-analyses after unsealing, robustness audits, the frozen evaluation scripts of the blind tests (copies for the record) and the release self-check | Sections 6.4, 7.5, 7.6, 7.11, 7.12, 8.4 |
| [`paper/`](paper/) | Every figure of the paper, drawn from the tables in [`../results/paper/`](../results/paper/), and the weekly series of the Jade Room seat-linkage defect | Figures 3–15 |

[`ms/ind/evaluate_account3.py`](ms/ind/evaluate_account3.py) writes the four-part report for one account, or compares two, from a table of per-game corrected scores that the user supplies (CSV or Parquet) or, on the authors' data, by account number. It never looks an account up by name and reads no game records. It needs the population parameter file that [`ms/ind/v7_60_build_params.py`](ms/ind/v7_60_build_params.py) builds from the replay caches; that file is not in the repository.
