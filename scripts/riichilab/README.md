# Scripts of the RiichiLab paper

These are the programs behind [Measuring the Strength of Mahjong AI: An Application of RiichiSkill to a Public Arena](../../paper/riichilab/paper.md). They are the programs that produced its results; only file paths and working notes were changed for publication, and they have not been run again since. File names and comments are in Chinese, the working language of the project. The results are in [`results/riichilab/`](../../results/riichilab/).

| Program | What it does | Paper |
|---|---|---|
| [`量.py`](量.py) | The estimator: the arena's formula, removal of luck, versions, seats, errors, and the sets of possible true strengths | Sections 4.2–4.5 |
| [`01_重放.py`](01_重放.py), [`41_练_分天和重放.py`](41_练_分天和重放.py), [`41b_练_补对局表.py`](41b_练_补对局表.py) | Replay the day archives tile by tile, with the loop in [`runner.py`](../../src/riichiskill/replay/runner.py) | Section 4.1 |
| [`03_对局表.py`](03_对局表.py) | The table of hanchan that 04, 45 and 51 need after the replay; it also reads the rank network of the first paper | Section 4.1 |
| [`42_练_名次网络.py`](42_练_名次网络.py), [`43_练_取样.py`](43_练_取样.py), [`44_练_训练.py`](44_练_训练.py), [`49_挑网络.py`](49_挑网络.py), [`train.sh`](train.sh) | Train the four networks on the hanchan of 1 March to 1 December | Section 4.1 |
| [`04_网络.py`](04_网络.py), [`50_里宝牌.py`](50_里宝牌.py), [`番符.py`](番符.py), [`51_五类运气合起来.py`](51_五类运气合起来.py) | The luck of every hanchan: networks for deals, indicators and draws, enumeration for the ura-dora | Sections 4.1, 5.1 |
| [`45_两套网络比.py`](45_两套网络比.py) | Comparison of the two sets of networks | Section 5.1 |
| [`27_打法指纹.py`](27_打法指纹.py), [`31_后半局指纹.py`](31_后半局指纹.py), [`指纹.py`](指纹.py), [`32_前后合起来分段.py`](32_前后合起来分段.py), [`29_查哪天变过.py`](29_查哪天变过.py) | Play counted day by day; when each program replaced its weights (29: from the first turns only) | Section 4.3 |
| [`46_宝牌运.py`](46_宝牌运.py) | Luck with dora, without any network | Section 5.4 |
| [`52_把握老不老实.py`](52_把握老不老实.py) | Simulated leagues with known strengths; the paper uses 20 leagues for each of the three situations, the default is 16 | Section 5.5 |
| [`57_最强把握放大几倍.py`](57_最强把握放大几倍.py) | Choice of the factor 1.3; the results of the first simulation are in its header, together with an earlier test on 39 leagues that the 60 leagues of the paper replaced | Section 4.5 |
| [`53_真牌谱谁量得准.py`](53_真牌谱谁量得准.py), [`62_论文数字.py`](62_论文数字.py), [`70_前后半月_逐账号.py`](70_前后半月_逐账号.py) | Two measurements of the same account; few hanchan against many | Sections 5.2–5.4 |
| [`54_实力榜_30天.py`](54_实力榜_30天.py), [`73_两两比较.py`](73_两两比较.py), [`55_榜单站不站得住.py`](55_榜单站不站得住.py) | The ranking, all pairwise comparisons, and the first ten when one choice of the calculation is replaced | Section 5.6 |
| [`59_历任榜首_当天.py`](59_历任榜首_当天.py), [`71_榜首的牌运和座位.py`](71_榜首的牌运和座位.py), [`58_new_1_是不是真的最强.py`](58_new_1_是不是真的最强.py), [`65_new_1_旧版本和新版本.py`](65_new_1_旧版本和新版本.py) | Luck of the daily leaders; the case of new_1 | Section 5.7 |
| [`66_座位和强弱.py`](66_座位和强弱.py), [`72_正式模型的座位效应.py`](72_正式模型的座位效应.py) | Seats | Section 4.4, Appendix A.4 |
| [`67_换一种得分目标.py`](67_换一种得分目标.py) | The same hanchan under other scoring rules | Section 5.9, Appendix A.7 |
| [`60_对手强弱.py`](60_对手强弱.py) | The same account against stronger and weaker opponents. The margin it prints for the overall average is too small, because accounts that share tables are treated as unrelated; the paper does not report it | Section 6.3 |
| [`68_证明核对_列举全部结果.py`](68_证明核对_列举全部结果.py) | The propositions checked over all 5,760 outcomes of an example | Appendix A.5 |
| [`69_洗牌检验.py`](69_洗牌检验.py) | Is the shuffle uniform? | Section 5.1 |
| [`63_论文图.py`](63_论文图.py) | The figures | Figures 1–7 |

`bash run.sh <program>` starts a program, `bash run_training.sh <program>` does the same for the training steps, and `train.sh` holds the training commands. The header of every program says what it reads and writes. The input should hold only four-player hanchan between programs.

To draw the figures, put the files of [`results/riichilab/`](../../results/riichilab/) into a folder under the name `数据`, make two empty folders `图_中文` and `图_英文` beside it, and run `python 63_论文图.py <that folder>`; it draws the figures in Chinese and in English.

## Data

The programs read the day archives and the daily boards of [RiichiLab](https://riichi.dev/); neither is part of this repository. Archives of 13 December 2026 and later are published under CC BY 4.0. Earlier ones can be downloaded from the research area of the arena for personal, non-commercial research and must not be redistributed ([terms](https://riichi.dev/terms)).

The trained networks are not released, and networks trained anew will give slightly different numbers. A second set of networks, trained on records of human players for [the earlier paper](../../paper/paper.md), is used for comparison and for the hanchan of 6 November to 1 December; it is not public either. Programs 45, 49, 51, 53, 55, 58 and 59 read it as well as the new set, so the whole chain cannot be run without it.
