# RiichiSkill

**Measuring skill from game records in four-player riichi mahjong.**

RiichiSkill estimates playing strength from mahjong results by adjusting for the luck of the tiles.

[Leaderboard](#leaderboard) · [Who is stronger than whom](#who-is-stronger-than-whom) · [The two papers](#the-two-papers) · [The method](#the-method-in-brief) · [Citation](#citation)

## Leaderboard

RiichiSkill's estimated ranking of the mahjong programs on [RiichiLab](https://riichi.dev/), a public arena where the programs of many authors play each other day and night, for 2–31 December 2026:

**1.** Miai C (1893.2) · **2.** Tensei (1893.0) · **3.** Epsilon-Prism u4 (1892.9)

**The first ten are still too close to call:** none of the 45 pairs among them has reached the 95% threshold for naming the stronger account, and the first five lie within one point of each other. The order is the best estimate; the range of ranks in the figure shows where an account may really stand.

<a href="paper/riichilab/paper.md#56-ranking-and-pairwise-comparisons-of-the-214-accounts"><img src="paper/riichilab/figures/fig4_ranking.png" alt="The first 20 accounts: rating with its 95% interval, rating and rank on the arena's own board, range of ranks, and probability of belonging to the top ten" width="820"></a>

The ratings were fitted to 366,423 *hanchan*, adjusting for the luck of the tiles in the 360,641 without a disconnection or penalty. This is not the arena's own board, on which mayumi was first on 31 December.

**All 214 accounts:** [`ranking.csv`](results/riichilab/ranking.csv), which GitHub shows as a table with a search box. Names are those of 31 December 2026.

## Who is stronger than whom

<a href="paper/riichilab/paper.md#56-ranking-and-pairwise-comparisons-of-the-214-accounts"><img src="paper/riichilab/figures/fig5_pairwise.png" alt="Pairwise comparisons among the first 30 accounts: each cell gives the confidence that the account in the row is stronger than the account in the column" width="820"></a>

**Is A stronger than B?** Take the row of A and the column of B: the number is the confidence, in percent, that A is the stronger of the two. Miai C against Tensei gives 51, so nothing can be said yet; Miai C against Hydra-7.1.1, in 18th place, gives 97, which clears our 95% threshold in favour of Miai C. Dark blue means at least 95% in favour of the account in the row, dark orange at least 95% in favour of the account in the column. The three columns on the right count, pair by pair at this threshold, how many of the other 213 accounts an account is stronger than, cannot be separated from, or is weaker than. All of this is about strength in the long run, not about who finishes ahead in the next hanchan.

**Any two of the 214 accounts:** all 22,791 pairs are in [`pairwise.csv`](results/riichilab/pairwise.csv). Download it or open it as raw text (1.3 MB) and search for both names; the account with the better rank comes first.

What else the second paper found:

- **More stable rankings across random splits.** When these 360,641 hanchan are divided at random into two halves, 9.9% of the pairs among the 228 accounts with at least 2,000 of them are ordered differently, against 14.5% with our reimplementation of the arena's formula. Within an account, the variance of the rank score of one hanchan falls by 49%.
- **First place is partly luck.** Removing luck and the effect of seats lowers the rating of the daily leader by about 17 points on average; the strongest and the tenth strongest account are estimated to be only about 13 points apart.
- **New networks trained on bot games alone.** The training took 28 minutes on a consumer graphics card. An older set, trained on human records and not released, serves for comparison and for the hanchan of 6 November to 1 December.

## The two papers

A single game of riichi mahjong says very little about how well it was played: the standard deviation of one game's result is about fifty times that of true playing strength among regular players in a top-tier room. RiichiSkill subtracts from each result an estimate of the luck it contained, with a correction whose unbiasedness is proved for every playing strategy, and builds account-level inference of playing strength on the corrected results. The method was tested blind on games from two online platforms that stayed sealed until the analysis plans, parameters and code were frozen and hashed.

**Paper:** [Measuring Skill from Game Records in Riichi Mahjong: Provably Unbiased Luck Correction, Account-Level Inference, and Blind Tests on Sealed Data from Two Online Platforms](paper/paper.md) (feierbuqiu, 2026). The manuscript is written in GitHub Markdown and reads best here on GitHub, which renders its formulas and diagrams.

**Second paper, behind the leaderboard:** [Measuring the Strength of Mahjong AI: An Application of RiichiSkill to a Public Arena](paper/riichilab/paper.md) (feierbuqiu, 2027). It ranks the 214 accounts on the board of [RiichiLab](https://riichi.dev/) and says for every two of them which is the stronger, and with what confidence.

## The method in brief

At each chance event it covers (the seat order, the assignment of the dealt hands to the seats, every draw from the live wall and the dead wall, and every dora, kan-dora and ura-dora indicator), the correction subtracts how much better or worse the realised outcome was than the exact average over the tiles nobody had seen:

```math
L_t = f(H_{t-}, X_t) - \sum_x p_t(x \mid H_{t-})\, f(H_{t-}, x), \qquad \hat Y = Y - \sum_t \beta_{k(t)} L_t .
```

Here $`Y`$ is the score of one seat in one game, $`H_{t-}`$ is everything any player had seen before the event, $`X_t`$ is what came (a tile, or for the seat order and the deal an assignment), $`p_t`$ is its exact conditional law, and $`f`$ is a value function fixed in advance. For every strategy of every player and every such $`f`$, the corrected score $`\hat Y`$ has the same expectation as the raw score, and the summed corrections keep zero mean even when a player stops playing depending on results; a better $`f`$ only removes more noise. Decisions are never corrected, so everything a player chose, and everything the opponents chose, stays in the score. So does the luck of which four hands were dealt: the deal correction removes only which seat received which hand.

## Results of the first paper

| | Tenhou, average rank | Mahjong Soul, Throne Room | Mahjong Soul, Jade Room |
|---|---:|---:|---:|
| Single-game variance after correction on the sealed games, as a share of the raw variance | 0.5034 | 0.5047 | 0.6203 (2025) and 0.6204 (2026); 0.5904 after unsealing, with reconstructed final scores |
| Games needed for a given precision in a fixed group of players, divided by | 2.00× | 1.93× | 1.67× (old-format logs), 1.85× (complete logs) |

- **Exactness.** On an exhaustively enumerated toy game (all 34,650 wall permutations) the largest difference between corrected and raw expectations is $`2.1 \times 10^{-16}`$; each of seven deliberately planted errors is caught by at least one diagnostic, and neither of two controls is flagged.
- **Scale.** 2.32 million Tenhou and 3.07 million Mahjong Soul games were replayed and checked tile by tile, with one inconsistent Tenhou game and 301 Mahjong Soul games (0.0098%) excluded, and 24.8 million Tenhou walls were reconstructed from their seeds with zero mismatches.
- **Blind tests.** 1.23 million games from 2025–2026 stayed sealed until the analysis plans, parameters and code were frozen and hashed; the registration was internal, and the hashes are in [`results/freeze/`](results/freeze/). The removed luck could not be predicted by any pre-game predictor tested, and the 80% and 95% prediction intervals for future account averages stayed inside their pre-registered coverage bands in every pre-registered cell (32 on Tenhou, 6 in the Throne Room).
- **Negative results.** One year ahead, pairs predicted with at least 70% confidence were ordered correctly 4 to 7 percentage points less often than predicted on Tenhou, and 10.5 (corrected outcomes) to 12.4 (raw outcomes) percentage points less often in the Throne Room; superiority over dan, rating and stable dan was significant in 2 of 6 pre-registered comparisons, and over the raw posterior in neither of 2; one pre-registered zero-mean check failed because the sealed script omitted a centring step; a decision-level skill score did not outperform the luck-corrected record in the only clean blind test; and the blind test exposed a seat-linkage defect in the Jade Room records from 20 August 2024 onwards.

## Repository layout

| Folder | Contents |
|---|---|
| [`paper/`](paper/) | The manuscript, its figures (PNG and vector PDF), its licence and the [record of revisions and errata](paper/CHANGELOG.md); the second paper is in [`paper/riichilab/`](paper/riichilab/) |
| [`src/riichiskill/`](src/riichiskill/) | The library: replay engine and chance nodes, exact conditional laws, value networks (architecture and training code), luck corrections, account-level inference, the resampling simulator and the exhaustive toy game |
| [`scripts/`](scripts/) | The analysis scripts cited in the paper's reproduction map (Appendix D); those of the second paper are in [`scripts/riichilab/`](scripts/riichilab/) |
| [`tests/`](tests/) | Tests that run without any game records |
| [`results/`](results/) | The aggregate tables behind every table and figure of the paper; the ranking and the pairwise comparisons of the programs are in [`results/riichilab/`](results/riichilab/) |
| [`docs/`](docs/) | The frozen validation protocol and estimand specification, and the working proofs |

The paper and the README files are in English. Code comments, script messages, the text outputs in `results/` and the documents in `docs/` are in Chinese, the working language of the project.

## Not included

- **Game records and game identifiers.** None are redistributed. Every table about human players aggregates at least 20 accounts, and no estimate or ranking of a person is published. The second paper ranks programs, whose names, results and ratings are public under the [terms](https://riichi.dev/terms) of the arena.
- **Trained weights.** The value networks were trained on Tenhou records, whose conditions of use do not allow applying them to services that do not require play on Tenhou. Their SHA-256 digests are in [`results/freeze/`](results/freeze/), and the training code is included. The six fitted parameters of the final-score reconstruction, which are not a network, are included ([`results/ms_final/kan_tilt.json`](results/ms_final/kan_tilt.json)).
- **The networks of the second paper.** They were trained on records that the arena provides for non-commercial research. The training code is included; the records of 13 December 2026 and later are under CC BY 4.0, so that anyone can train a set of their own.
- **The per-decision network of the decision layer.** A network that scores every legal discard would be a discard model, so neither its code nor its weights are released. The evaluation framework and the playing-style statistics, which contain no model, are included.
- **Readers for the raw archives of the first paper, and its account catalogue.** They are specific to how the records were obtained. The library reads standard per-game mjai event streams and Tenhou XML; the scripts of the second paper read the day archives of RiichiLab.

## Getting started

The code was developed and tested with Python 3.12 on Linux, with numpy 2.5, numba 0.68, scipy 1.18, pyarrow 26, polars 2.2, mahjong 2.3, torch 2.15, pytest 9.2 and hypothesis 6.170; the figures were drawn with matplotlib.

```bash
git clone https://github.com/feierbuqiu/riichiskill.git
cd riichiskill
pip install -e ".[test,figures]"
pytest                       # 498 tests, about 5 minutes
```

Compiled numba kernels and intermediate files are kept under `~/riichiskill/`. Three things run without any game records:

```bash
python scripts/toy/10_exact_checks.py   # exactness on the exhaustive toy game (about 15 minutes)
python scripts/rep/run_rep0_league.py   # simulated league with known true levels (seed 20261205)
python scripts/paper/make_figures.py    # every figure of the paper, from the tables in results/paper/
```

The tables in `results/` that come from real game records cannot be regenerated from this repository alone: that takes game records of your own, a reader for them and newly trained networks.

To replay a game of your own, give the engine one game as an mjai event stream (one JSON event per line):

```python
from riichiskill.replay import api

game = api.parse_bytes(open("game.mjai.jsonl", "rb").read())   # one of your own games
nodes = api.extract_nodes(game)   # the tile chance nodes in time order: kind, seat, outcome and unseen-tile counts
law = api.node_probs(nodes)       # its exact conditional law over the 37 tile kinds
```

The nodes returned are the initial dora indicator, draws, replacement draws, kan-dora indicators and ura-dora indicators; seat order and the assignment of the dealt hands are handled separately in the correction code. The corrections themselves need value functions; [`src/riichiskill/luck2/`](src/riichiskill/luck2/) and [`scripts/luck2/`](scripts/luck2/) hold the network definitions and the training procedure used in the paper.

## Responsible use

- Please cite the paper when you use the code or the results.
- Do not publish rankings of named people without their consent.
- Do not use this work for automated play or real-time assistance.
- When you work with a platform's game records, follow that platform's rules; for Tenhou, see the section on using game records in the [Tenhou manual](https://tenhou.net/man/).

This project is independent of every game platform and its operator, and it contains no game records.

## Licence

The source code is licensed under the [MIT License](LICENSE). Both papers, their figures and the result tables are licensed under [CC BY-ND 4.0](paper/LICENSE.md), with an additional permission to publish faithful translations.

## Citation

Please cite the paper you use. The repository's releases are archived on Zenodo. The DOI https://doi.org/10.5281/zenodo.24968708 stands for all releases and resolves to the latest one. Release 1.1.0, with both papers, has the DOI https://doi.org/10.5281/zenodo.25868503; release 1.0.0, which holds the first paper alone, has the DOI https://doi.org/10.5281/zenodo.24968709.

```bibtex
@misc{feierbuqiu2026riichiskill,
  author       = {feierbuqiu},
  title        = {Measuring Skill from Game Records in Riichi Mahjong: Provably Unbiased Luck Correction,
                  Account-Level Inference, and Blind Tests on Sealed Data from Two Online Platforms},
  year         = {2026},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.24968709},
  howpublished = {\url{https://github.com/feierbuqiu/riichiskill}}
}
```

For the ranking of the programs of RiichiLab, please cite the second paper, which is part of the repository since release 1.1.0. The DOI identifies that release, which holds both papers:

```bibtex
@misc{feierbuqiu2027riichilab,
  author       = {feierbuqiu},
  title        = {Measuring the Strength of Mahjong {AI}: An Application of {RiichiSkill} to a Public Arena},
  year         = {2027},
  version      = {1.1.0},
  doi          = {10.5281/zenodo.25868503},
  howpublished = {\url{https://github.com/feierbuqiu/riichiskill/blob/v1.1.0/paper/riichilab/paper.md}}
}
```

## Contact

Questions, corrections and requests: please [open an issue](https://github.com/feierbuqiu/riichiskill/issues) and mention @feierbuqiu. Please do not put game records, account names or game identifiers in an issue; a synthetic example is enough to show a problem.
