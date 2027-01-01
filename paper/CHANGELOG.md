# Revisions and errata

The papers are revised in place. This file records every public revision of each paper, newest first, and every correction made after publication; the wording of each earlier revision remains available in the repository history.

| Date | Changes |
|---|---|
| 2027-01-01 | Release 1.1.0 of the repository, archived at https://doi.org/10.5281/zenodo.25868503, which adds the second paper (below). This paper is unchanged. |
| 2026-12-08 | Release 1.0.0 of the repository, archived at https://doi.org/10.5281/zenodo.24968709. The paper is the revision described in the next row, unchanged. |
| 2026-12-08 | Corrections and narrower wording after a review of the public repository; no result changed. The abstract and Section 7.6 give the Throne Room shortfall of pairwise confidence under both corrected and raw outcomes (10.5 and 12.4 percentage points), with pair counts. Section 4.11 describes the networks as they were trained: the draw and indicator networks are multilayer perceptrons, the draw network scores 12 classes of candidate tile, the deal network has residual connections, and the regression target is the change in the rank predictor's output over the hand. Section 7.10 states how dan periods were trimmed and no longer attributes the difference between 7-dan and 8-dan to promotion alone. Table 19 marks the top 20 of 162 accounts at 2,000 games. Section 7.9 states that the doubled training set added old-format Jade positions only. Section 4.12 gives the counts of excluded games (triple ron 324, no consistent indicator configuration 327, hand evaluation 16; no nagashi mangan occurred), presents the behavioural reading of Table 5 as a hypothesis and states how its classes and standard errors were formed. Table 9 states the numerator and denominator of the reconstructed-score ratio. Smaller clarifications in Sections 3.1, 3.3, 3.4, 4.8, 5.7, 7.5 and 8.5 and in the closing statements. Code: an external score table is sorted by date before it is truncated; the fitted kan-dora parameters are installed with the package; two tests added (498 in the public repository). |
| 2026-12-08 | The status paragraph at the head of the paper is removed. Narrower wording and fuller reporting of existing results after a second review; no result changed. The abstract describes the method as an unbiased luck correction with account-level inference built on it, and separates the pre-registered Jade Room variance ratio (0.62) from the re-analysis after unsealing (0.59). Section 4.3 states that the composition of the four dealt hands is not corrected, and Section 4.11 states what cross-fitting does and does not guarantee. Section 7.2 reports the two whole-wall statistics with p below 0.05 and no longer calls the three-of-circles check closed. Section 7.3 states that pooled category means are zero by construction. Section 7.4 adds the third Jade Room ratio (0.596). Section 7.8 adds the precision of the sampled Jade Room games (66.4% average pairwise confidence at 130 sampled games, against 81.9% for the 1,000 complete games they represent) and an example with a fixed gap between two players. Section 7.10 reports all six comparisons between dan levels. Sections 5.4 and 8.4 add the covariance of games played at the same table, the simplifications of the account-level model and the games excluded after play. Table 13 prints one interval bound to three decimals. The count of planted errors is seven with two controls, as in Table 8. |
| 2026-12-08 | The abstract and the conclusion include the Tenhou factor (2.00) next to the Mahjong Soul factors; Section 8.3 states that the 496 tests needing no game records are in the public repository, and that they pass; the last sentence of the conclusion refers to the measured effects in Section 8.4; Table 12 writes the absolute value of z in a notation that every Markdown renderer displays the same way. |
| 2026-12-08 | First publication. |

## Second paper

[Measuring the Strength of Mahjong AI: An Application of RiichiSkill to a Public Arena](riichilab/paper.md)

| Date | Changes |
|---|---|
| 2027-01-01 | Release 1.1.0 of the repository, archived at https://doi.org/10.5281/zenodo.25868503, the first that contains this paper. The text is that of the first publication, unchanged. |
| 2027-01-01 | First publication. |

## Errata

None so far. To report an error, please [open an issue](https://github.com/feierbuqiu/riichiskill/issues).
