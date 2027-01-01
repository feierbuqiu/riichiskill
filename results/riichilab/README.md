# Results of the RiichiLab paper

Tables behind [Measuring the Strength of Mahjong AI: An Application of RiichiSkill to a Public Arena](../../paper/riichilab/paper.md), for the 366,423 hanchan that programs played against each other on [RiichiLab](https://riichi.dev/) from 2 to 31 December 2026. The programs that wrote them are in [`scripts/riichilab/`](../../scripts/riichilab/).

**The two tables most readers will want**

| File | Contents |
|---|---|
| [`ranking.csv`](ranking.csv) | The 214 accounts on the board of 31 December: rating, 95% margin of error, range of ranks, probability of being the strongest and of belonging to the top ten, and rating points that came from luck (the small effect of seats included) |
| [`pairwise.csv`](pairwise.csv) | All 22,791 pairs of accounts: difference in rating with its 95% margin of error, and the confidence, in percent, that the first account is the stronger, with our method and with the arena's formula |

To look up two accounts, search `pairwise.csv` for both names; the account with the better rank comes first. A confidence of 50 means that nothing can be said. The paper regards two accounts as separated when the confidence is at least 95, in favour of the first account, or at most 5, in favour of the second. It is about strength in the long run, not about who finishes ahead in the next hanchan. The confidence is counted over 10,000 sets of possible true strengths; it is not derived from the margin of error, so it can reach 95 while the difference is still a little smaller than the margin.

**The other tables.** Some of them have Chinese keys or column names.

| File | Contents | Paper |
|---|---|---|
| [`ranking.json`](ranking.json), [`pairwise_summary.json`](pairwise_summary.json) | The ranking as used for the figures; totals of the pairwise comparisons | Section 5.6, Appendix A.6 |
| [`instrument_tests.json`](instrument_tests.json), [`repeatability.json`](repeatability.json), [`month_halves.json`](month_halves.json), [`month_halves.csv`](month_halves.csv) | Two measurements of the same account; few hanchan against many | Sections 5.2–5.4, Figure 2 |
| [`simulation.json`](simulation.json), [`strongest_factor_choice.json`](strongest_factor_choice.json) | Stated confidence against the truth in simulated leagues; the first simulation for the factor 1.3 | Sections 4.5, 5.5, Figure 3 |
| [`shuffle_check.json`](shuffle_check.json), [`shuffle_check_cells.csv`](shuffle_check_cells.csv) | Test of the shuffle | Section 5.1 |
| [`daily_leaders.csv`](daily_leaders.csv), [`leaders_luck_and_seats.json`](leaders_luck_and_seats.json), [`daily_351.json`](daily_351.json), [`new_1_versions.json`](new_1_versions.json) | Luck of the seven accounts that led the 28 daily boards; the case of new_1 (account 351) | Section 5.7, Figures 6 and 7 |
| [`seats.json`](seats.json), [`seat_effects.json`](seat_effects.json) | Uneven seats and their effect | Section 4.4, Appendix A.4 |
| [`objectives.json`](objectives.json), [`objectives_from_6_november.json`](objectives_from_6_november.json) | The same hanchan under other scoring rules | Section 5.9, Tables 9 and 10 |
| [`proof_checks.json`](proof_checks.json) | The propositions checked exactly on an example | Appendix A.5 |

Some files are the output of a program under another name: `daily_leaders.csv` comes from 59, `instrument_tests.json` from 53, `simulation.json` from 52 and the two `objectives` files from 67. `ranking.json` and `ranking.csv` were put together from the output of 54, `daily_351.json` from the daily boards, and `strongest_factor_choice.json` from the first run of 57; no program for these last steps is included.

Accounts are programs, not people. Their names, results and ratings are public under the [terms](https://riichi.dev/terms) of the arena; names are those of 31 December 2026, or of the day in question for the daily leaders. Hanchan with human players are not included. The folder contains no game records.

The tables are licensed under CC BY-ND 4.0, like the paper ([`../../paper/LICENSE.md`](../../paper/LICENSE.md)). They were computed from records published by RiichiLab; those of 13 December 2026 and later are under CC BY 4.0.
