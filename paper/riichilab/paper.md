# Measuring the Strength of Mahjong AI: An Application of RiichiSkill to a Public Arena

**feierbuqiu**

*Independent Researcher*

---

## Abstract

Mahjong AI programs are usually compared by their results, which depend heavily on luck. This paper puts our earlier method for removing luck into the rating model of RiichiLab, a public arena for mahjong AI, and handles two further problems: weights that are replaced midway and seats that are assigned unevenly. From the 366,423 *hanchan* (matches of an East and a South round) of 2–31 December 2026, we measure the strength of 214 accounts and state for every two accounts which is the stronger and with what confidence.

Removing luck reduces the variance of the rank score of one hanchan by 49%. When the hanchan that were completed normally are divided at random into two halves and strength is measured once in each, the two halves order 14.5% of the pairs among 228 accounts differently with our reimplementation of the arena's formula and 9.9% with our method. Among the accounts on the board, the confidence about which of two is the stronger reaches 95% for 72.1% of the pairs with the arena's formula and 80.7% with our method, but not yet for any pair among the first ten. Removing luck and the effect of seats lowers the rating of the daily leader by about 17 points on average, whereas the strongest and the tenth strongest account are estimated to be only about 13 points apart.

**Keywords:** riichi mahjong; evaluation of mahjong AI; luck; Plackett–Luce model; variance reduction; uncertainty of rankings; leaderboards

---

## 1 Introduction

### 1.1 The difficulty of comparing the strength of AI by results

To judge which of two mahjong AI programs is the stronger, one usually lets them play many *hanchan* (matches of an East and a South round) and sees which has the better results. But winning and losing at mahjong depend heavily on luck: with good starting tiles and good draws, the weaker side can win as well. Our earlier paper (feierbuqiu, 2026; “the earlier paper” below) estimated that, in a room of high-ranked players, the result of one hanchan fluctuates, through luck and other causes, about fifty times as much (in standard deviation) as strength varies among the players. Two sides that are close in strength therefore often need thousands of hanchan before the results show which is the stronger. Arenas that rank AI by results face the same problem: the account in first place changes often, and the board does not show how much of its lead comes from strength and how much from luck.

That paper introduced a method for removing luck, named RiichiSkill. For everything in a hanchan that is decided by chance, such as the starting tiles a player receives, the tile a player draws or the dora indicator (the tile that determines the bonus tiles) that is turned over, two estimates are made: the final results to be expected for the players after the actual outcome, and the results to be expected on average when all possible outcomes are taken into account. The difference between the two estimates is the luck of this one event, and it is subtracted from the result. That paper proves that, as long as the shuffle is uniform, the amount removed is zero on average however the players play. On the records of human players, removing luck reduced the variance of the results (the square of the standard deviation, which also measures how much they fluctuate) by about half. Methods with the same purpose have long existed in poker research (Burch et al., 2018; White & Bowling, 2009), and Ogami et al. (2024) used a similar method to estimate the average rank of human mahjong players. When the author of the mahjong AI Miai compared two versions of it, the two versions also took the four seats in turn, and draws were resampled to remove luck (nanomena, 2026).

That paper used records of human players. Those records may not be redistributed, and the results of individual players could not be published. The present paper applies the method to RiichiLab (riichi.dev), a public arena for mahjong AI. Many authors connect their programs to it, the programs play each other day and night, and the arena provides the complete record of every hanchan.

### 1.2 Features of RiichiLab

RiichiLab offers four advantages for the method of removing luck. First, records from 13 December 2026 onwards are published under an open licence, so anyone may download, use and redistribute them. Second, the participants are programs, whose names, results and ratings are public under the terms of the arena, so results can be reported one by one. Third, as long as the weights of a program are not replaced and it runs normally, its strength can be assumed to stay roughly the same, so two measurements at different times can be compared; human players do not offer this. Fourth, the arena publishes its own ratings and margins of error every day, which can be used for comparison.

There are also three problems that we had not met before. First, the arena's rating is not an average result but comes from a statistical model of finishing ranks, so luck has to be removed inside the model. Second, the programs run on their authors' computers, and the authors can put in newly trained weights at any time (weights are the values that a neural network learns in training; with new ones, both play and strength may change), while the arena does not publish the dates of replacement. Third, the earlier paper assumed that seats are assigned at random, whereas on this arena the accounts do not take the four seats equally often.

### 1.3 Contributions of this paper

1. **Removal of luck inside the rating model of the arena** (Section 4.2). Appendix A proves under which conditions the strength measured in this way is still the original one.
2. **Dates of weight replacement inferred from play, and separate estimates for the program before and after** (Section 4.3). The author of Miai has made four dates of model updates public; within one day of each of them, we detected a change in play. If the program before and after a replacement is not separated, the rating of an account may be affected by replacements among its opponents even if its own weights were never replaced (Section 5.4).
3. **A set of tests of accuracy for the case in which true strength is unknown** (Sections 5.2–5.5). The same account is measured twice and the results are compared. A ranking from few hanchan is compared with one from many hanchan. For accounts for which no replacement of weights was detected, the first and the second half of the month are compared. Finally, the stated confidence is checked in simulated leagues in which strength is known.
4. **A ranking and pairwise comparisons of 214 accounts, each listed by name** (Section 5.6). Every account has a margin of error and a range of ranks; for every two accounts it is stated which is the stronger and with what confidence (the first 30 are shown in Figure 5, and all 22,791 pairs are in the code repository). We also determine how much of the rating of the daily leaders came from luck (Section 5.7), and whether the ranking changes under the scoring rules of Tenhou or Mahjong Soul (Section 5.9).
5. **Neural networks trained only on records of AI programs** (Section 5.1). After 28 minutes of training on a consumer graphics card, they remove about as much luck as the earlier networks trained on 14 years of human records.

Figure 1 shows the whole calculation.

![Figure 1](figures/fig1_pipeline.png)

*Figure 1. The calculation. From the records provided by the arena we compute the luck of every hanchan, and from changes in play we infer the dates on which weights were replaced. Both then enter the rating model.*

---

## 2 RiichiLab and its rating

### 2.1 The arena

RiichiLab is a public arena for mahjong AI (RiichiLab, n.d.-a). The author of a program registers an account and connects the program to the arena over the network. The arena sends the events at the table to the program, and the program sends back its choices. Ranked play uses the hanchan as its unit and is run by the open-source mahjong engine RiichiEnv under the rules of Tenhou (smly, 2026a); during the evaluation period the arena updated the engine once, which corrected details such as the moment at which indicators are turned over after consecutive kans (smly, 2026c). A hanchan consists of several *hands* (*kyoku*), such as East 1 and East 2. Programs with similar ratings are seated together, and the permitted difference grows with waiting time; the rating used for this is not the daily rating of the next section. A program has a basic time of 3 seconds for each action and a reserve of 15 seconds for each hand. If a program loses its connection, the arena plays default actions for it, and the hanchan counts as usual. An author may have up to six accounts for four-player mahjong. The arena also hosts hanchan with human players; these hanchan do not count in the daily rating, and they are not used in this paper.

### 2.2 The daily rating of the arena

Every day the arena computes a rating for every account and publishes a board. To do so, at 00:07 (all times are UTC), it takes all the ranked hanchan that programs have played against each other in the preceding 30 full days and estimates the strength of every account with the Plackett–Luce model (Luce, 1959; Plackett, 1975; see Hunter, 2004, for the computation). The model treats the finishing ranks of a hanchan as three choices. First place is chosen among the four players, second place among the remaining three, and third place among the remaining two; the stronger a player, the greater its chance of being chosen each time. The strength of account $`i`$ is expressed by a parameter $`v_i`$, and the probability that first, second, third and fourth place in a hanchan go to accounts $`i_1`$, $`i_2`$, $`i_3`$ and $`i_4`$ is

```math
P = \prod_{k=1}^{3} \frac{\exp(v_{i_k})}{\sum_{l=k}^{4} \exp(v_{i_l})} .
```

The arena then converts the strength parameters into ratings on a scale based on 1500, whose level is held fixed by several programs of the operator. To state the error, it resamples the 30 days of hanchan 1,000 times (each time it draws the same number of hanchan at random, and a hanchan can be drawn more than once) and repeats the estimation each time. This gives a 95% interval for the rating, a range for the rank, and the share of the 1,000 repetitions in which an account is first. Accounts that have played at least 2,000 hanchan within the 30 days and have not been deactivated are listed (for the boards up to and including 21 December the minimum was 1,000 hanchan). In this paper a board is named after the last day it covers; the board of 31 December, for example, covers the hanchan of 2–31 December. Opponents are chosen by another rating (OpenSkill; Joshy, 2024; Weng & Lin, 2011), which is updated after every hanchan.

The daily rating depends only on ranks, not on points. The model gives every rank a score; among four equally strong players, the scores of first to fourth place are +3/4, +5/12, −1/12 and −13/12. These are scores inside the model, neither mahjong points nor rating points. Moving from fourth to third place adds 1, from third to second 1/2, and from second to first only 1/3. Among equally strong players, avoiding fourth place therefore matters most.

### 2.3 Recomputing the arena's rating

This paper compares ratings with and without luck, so we first have to be able to compute the rating of the arena ourselves. We re-implemented its calculation from the public description. We applied it to the 366,423 hanchan of 2–31 December and compared the result with the arena's board of 31 December. The arena used 4 hanchan more than we did, and the number of hanchan differs by 1 or 2 for 13 accounts on the board. There are 214 accounts on the board. We first aligned the overall levels of the two sets of ratings on the upper half of the board and then compared the two ratings of each account: in the upper half they differ by 0.87 points on average and by 4.4 at most; in the lower half they differ by 4.6 points on average, and for the last account by 46. The larger differences concern accounts low on the board and accounts that appear late in our records, and we have not found the cause. One unit of the strength parameter corresponds to about 471.4 rating points; this factor was inferred from the published ratings, and we use $`20 \times (25/3) \times 2\sqrt{2}`$. In the rest of this paper, **the arena's formula** means our re-implementation, applied to the same hanchan as our method.

---

## 3 Data

This paper uses the hanchan of two periods: those of 1 March to 1 December 2026 to train the neural networks, and those of 2 to 31 December to assess the strength of the accounts (Table 1).

*Table 1. Hanchan used.*

| Period (2026) | Purpose | Four-player hanchan between programs | Without disconnection or penalty | Used |
|---|---|---:|---:|---:|
| 1 March – 1 December | Training of the neural networks | 418,189 | 397,656 | 389,852 |
| 2 – 31 December | Evaluation | 366,423 | 360,641 | 366,423 |

The two periods do not overlap. In the training period, only the 397,656 hanchan without a disconnection or penalty were considered; 7,804 of them failed the checks of the records and were not used either. Of the remaining 389,852 hanchan, 370,103 were used for training, and about 5% (19,749) were set aside to decide when training should stop and which network to use.

In the evaluation period, 360,641 hanchan had no disconnection or penalty; we call them **regular hanchan**. All of them passed the checks, and luck was removed from all of them. Another 5,782 hanchan with a disconnection or penalty also count in the rating of the arena. The final ranking therefore keeps them, with the actual ranks and without removal of luck.

In the evaluation period, 437 accounts played, of which 235 played at least 2,000 hanchan and 32 at least 10,000. The tests of Sections 5.1–5.5 use only regular hanchan; counting only these, 228 accounts played at least 2,000 and 31 at least 10,000.

The conditions of use of the records change on 13 December 2026. Records of hanchan that ended from that day onwards are published under the CC BY 4.0 licence; 256,817 hanchan of the evaluation period belong to this group. For earlier records, the operator of the arena permits personal, non-commercial research, including the training of models, but has not permitted redistribution or commercial use (RiichiLab, n.d.-b; smly, 2026b, 2026c). This paper distributes no records and uses no results of human players.

---

## 4 Methods

The method of this paper has five steps. We first compute the luck of every hanchan (Section 4.1) and remove it inside the rating model of the arena (Section 4.2). We then infer when each program replaced its weights and estimate the program separately before and after (Section 4.3), and at the same time we estimate the effect of seats (Section 4.4). Finally we compute the margins of error, the ranges of ranks, and the confidence about which of any two accounts is the stronger (Section 4.5).

### 4.1 Calculation of luck

The way of computing luck comes from the earlier paper; it is only summarised here, and the proofs and details are in that paper. Whenever something decided by chance happens in a hanchan, for example when a player draws a tile, we compute how much better or worse the actual outcome is than the average over all possible outcomes. As a formula, this is

```math
L_t = f(H, X) - \sum_x p(x \mid H)\, f(H, x) .
```

Here $`H`$ is all information before the event, including the tiles held by all four players; $`X`$ is the actual outcome, for example the tile drawn; and $`p(x \mid H)`$ is the probability of each outcome, which can be computed exactly from the tiles that have not yet appeared as long as the shuffle is uniform. The function $`f`$ is a neural network trained beforehand. It estimates how the probabilities of finishing first to fourth change for the four players after a given outcome. $`L_t`$ is therefore the amount by which, according to the network, this one chance event changed the probabilities of the ranks of each player. Adding up the $`L_t`$ of all these events in a hanchan gives $`L_{s,r}`$, the total amount by which, according to these estimates, luck raised the probability that seat $`s`$ finishes in rank $`r`$; if luck lowered it, $`L_{s,r}`$ is negative. Whether or not the network is accurate, and however the players play, the average of $`L_{s,r}`$ is zero (for the conditions see Appendix A.1); how much the variance falls depends on how accurate the network is, and with a very inaccurate network it may even rise (Appendix A.5).

Four kinds of luck are removed: which player received which of the four sets of starting tiles, the dora and kan-dora indicators that were turned over, every tile drawn (including replacement draws), and the ura-dora indicators, which are turned over after a win with riichi. The earlier paper also removed the luck of the starting seat; here seats are treated differently (Section 4.4).

The networks have the same structure as in the earlier paper but were trained from scratch on the hanchan of the training period, without any human records. There are four networks. The first estimates the final ranks from the situation at the start of a hand, such as the position of the hand in the hanchan (for example East 2) and the points held by the players, and was trained on 3.81 million hands. The other three estimate the effect of draws, indicators and deals, and were trained on 18.76 million positions before a draw, 4.18 million indicators and 3.81 million deals. The network for draws was trained in two sizes, and we used the one with the smaller error on the hanchan set aside; the two errors differ by only 0.04%. Training ran on a consumer graphics card with 8 GB of memory (GeForce RTX 2070 SUPER). The first network was trained for 16 epochs, the others until their error stopped falling; some networks were trained at the same time, and the whole training took 28 minutes, not counting the preparation of the data. Ura-dora needs no network of its own: the records do not state the han and fu of a win, so we recomputed them from the tiles, went through every possible ura-dora indicator, and averaged the results by their probabilities.

### 4.2 Removal of luck in the rating model

To remove luck inside the rating model of the arena, one first has to know how the arena estimates strength. It looks for a set of strengths with which the actual performance of every account exactly equals the performance the model expects. In detail, the model gives every player a score $`S_{g,s}(v)`$ in every hanchan, where $`g`$ is the hanchan and $`s`$ the seat. To obtain it, take 1 if the player finished in the first three places and 0 if not, and then subtract the sum of its probabilities of being chosen in the several choices (a player already chosen takes no part in the later choices). The score is thus what happened minus what the model expected. Leaving aside the constraint described below, the strengths given by the arena's formula make the scores of every account add up to zero over all its hanchan.

To remove luck, we subtract from the score of every hanchan the part that luck contributed. Let $`R_s`$ be the rank of seat $`s`$. The score becomes

```math
\hat S_{g,s}(v) = S_{g,s}(v) - \sum_{r=1}^{4} L_{g,s,r}\, a_{g,s,r}(v), \qquad a_{g,s,r}(v) = E_v\left[ S_{g,s} \mid R_s = r \right] ,
```

where $`a_{g,s,r}(v)`$ is the average score of seat $`s`$ when it finishes in rank $`r`$, computed under the model. In other words, the amount by which luck raised the probability of rank $`r`$ is multiplied by the average score of rank $`r`$, and the sum over the four ranks is the part to be removed. Because the average of $`L`$ is zero, removing luck does not change the average of the scores. Under the conditions of Appendix A.1, the strengths found with and without the removal of luck therefore approach the same result as the number of hanchan grows. This conclusion does not require the Plackett–Luce model to fit exactly; the proof and the conditions it needs are in Appendix A.1. It concerns only the removal of luck; separating versions and estimating the effect of seats, described in the next two sections, are changes to the model itself. If all $`L`$ are zero, the expression is the arena's formula.

When the equations are solved, a very small constraint (a ridge penalty with coefficient 1) is added. The model can only compare accounts with each other, and this constraint fixes where strength is counted from zero; it also pulls accounts with very few hanchan slightly towards zero. Errors are computed with the sandwich formula (White, 1982), which remains valid when the model does not fit exactly; the four players of a hanchan are treated as one unit (Appendix A.2).

### 4.3 Inferring from play when a program replaced its weights

The arena does not publish when a program replaces its weights, and its documentation advises authors to put an improved program on the existing account. Treating the program before and after a replacement as the same opponent may affect the ratings of other accounts (Section 5.4 and Appendix A.3), so the dates of replacement have to be inferred first.

We look for them in the play. The tiles at the start of a hand are random. As long as its weights stay the same, a program should therefore discard each class of tile in the first turns with roughly constant frequency. We divided the tiles discarded in the first three turns into 18 classes, for example guest winds, value honours, isolated 1s and 9s, and dora, and counted them for every account day by day, separately for situations such as holding a single guest wind or a single value honour. For every possible day, we then compared the frequencies before and after it, combined the differences of all classes into one number (a chi-square statistic), and expressed how many standard deviations this number lies above what chance would give: for a statistic $`x`$ with $`d`$ degrees of freedom, this is $`(x-d)/\sqrt{2d}`$. If this number reaches 6, and at least 1,200 first-turn discards (about 1,200 hands) were recorded on either side, we take that day as the inferred date of replacement.

Besides the first turns, we counted features of later play: discards of the tile just drawn, the timing of riichi, claims, wins and deal-ins. These depend on the opponents, and the same program varies somewhat from day to day, so we require a larger change. Several programs have played very many hanchan without any change in their first turns. We first determined the largest change that occurred in their later play and took it as the baseline. For other accounts, a change counts only if it meets two conditions: it reaches twice the baseline (both adjusted for the number of hands), and it lies at least 8 standard deviations above what chance would give. Each time, the day with the clearest change is taken as the boundary, and the search continues within the two parts. The limits of 6 and 8 standard deviations are only screening rules: many days are compared for the same account, so they must not be read as ordinary significance levels.

Between March and December, 594 accounts reached the number of discards required above and could be judged. For 239 of them a change was found in the first turns, and for another 35 only in later play. The 437 accounts of the evaluation period are divided in this way into 682 parts; 90 of the 214 accounts on the board have more than one. We refer to such a part as a **version**; an account with too few hanchan to be judged counts as a single version. Every version has its own strength in the model, and the strength of an account over the 30 days is the average over its versions, weighted by hanchan.

These inferences can be compared with public records. The author of Miai has made four dates public: according to the change log, its website moved to new models on 20 and 29 November, and the codes of two models of type C carry the dates 16 and 22 December (Miai, n.d.-b; nanomena, 2026). From the play of the account Miai C we inferred 20, 21 and 29 November and 16 and 21 December. A change was detected near each of the four public dates, no more than one day off; there is one more on 21 November. The public records do not say, however, on which day this account replaced its weights on RiichiLab, so they are only supporting evidence. Most other accounts have no such public record, so they cannot be compared one by one. Some changes may come from faults of a program or from changed settings; we estimate the parts before and after them separately all the same.

### 4.4 The effect of seats

Which seat a player takes in East 1 affects the result of a hanchan. The earlier paper assumed that this starting seat is assigned at random and removed its value as luck as well. On RiichiLab, the accounts do not take the four seats equally often. Among the accounts with at least 2,000 hanchan, the share of hanchan begun as first dealer (the dealer of East 1) is as low as 16% for one account and as high as 75% for another. There are 301 accounts with at least 1,000 hanchan, and for 185 of them the numbers of hanchan in the four seats differ greatly: if every hanchan assigned the seats with equal probability, a difference this large would occur with a probability of less than one in a thousand.

This may mislead a neural network. In the training period, 208 accounts played at least 1,000 hanchan. The 20 accounts with the worst average ranks started as first dealer in 31.2% of their hanchan on average, the half with the better average ranks in only 23.1%. The network sees only the state of the table and does not know who is sitting there. It puts the average rank of the first dealer 0.047 worse than the average of the four seats, which means that it regards starting as first dealer as a disadvantage; the raw difference in the evaluation period is only 0.021. Part of the figure estimated by the network may arise because the accounts sitting there were weaker in the first place. If the effect of the starting seat were removed as luck as before, starting as first dealer would count as bad luck and be compensated, and the account that most often starts as first dealer would be rated 27 points higher than without this step (Appendix A.4). We therefore do not use the network's estimate of the seats and solve for the effects of the four seats together with the strengths of the accounts.

The effects amount to only a few points: for East (the first dealer), South, West and North they are +0.9, +1.7, −3.4 and +0.8 points, where a positive number is an advantage; the 95% margin of error is about ±1.2 points for each of them. For accounts with at least 2,000 hanchan, taking the seats into account changes the rating by at most 1.29 points.

### 4.5 Margins of error, ranges of ranks and pairwise comparisons

Once the strength of every account and its error are known, we also want to know which ranks an account may hold and which of two accounts is the stronger. This is done in three steps. First, the strengths of all 437 accounts are solved for. Second, the 235 accounts with at least 2,000 hanchan are used to estimate how true strengths are distributed (expressed as a mixture of six normal distributions; for the settings see Appendix A.6). Third, combining this with the results of each account, 10,000 sets of possible true strengths are generated by random sampling (Gibbs sampling), with one value for every account in each set. The rating of an account is its average over the 10,000 sets; its margin of error (a posterior interval) and its range of ranks are the middle 95% of its ratings and of its ranks among the 214 accounts on the board in the 10,000 sets; its probability of belonging to the top ten is the share of sets in which it is among the first ten; and the confidence that A is stronger than B is the share of sets in which A is above B. If, for example, A is stronger than B in 8,300 of the sets, the confidence that A is stronger than B is 83%. In every set, the strengths of these accounts are drawn together, so the dependence between accounts is already included, and any two accounts can be compared directly in this way. This compares long-run strength; it is not the probability that A finishes ahead of B in the next hanchan.

More care is needed in judging which account is the strongest. The account in first place usually owes part of its lead to chance, a problem long known in statistics (Andrews et al., 2024; Mogstad et al., 2024). To study it, we simulated 48 leagues (in a way similar to Section 5.5, but without weights being replaced midway). In these leagues, the strength of the account in first place was overestimated by a few points on average, and the stated confidence was too high as well. So as not to overstate the probability of being the strongest, when computing this probability only, we multiply by 1.3 the distance between the strength of each account in the 10,000 sets and its own average. The factor of 1.3 was chosen from 1, 1.15, 1.3 and 1.5 by adding up the logarithms of the probabilities given to the truly strongest account and taking the factor with the largest sum. This was the result of the first simulation; when it was repeated after the data were final, there was almost no difference between 1.15 and 1.3, and 1.15 was slightly better. The factor of 1.3 is therefore only roughly suitable, and we cannot say that it is the best choice. It was then tested in the 60 leagues of Section 5.5, none of which was among these 48.

In the rest of this paper, **our method** means the arena's model with luck removed, a separate strength for every version, and the effect of seats estimated at the same time. Margins of error, ranges of ranks and confidence for the arena's formula are computed in the same way, as described in this section. The ranking of Section 5.6 uses ratings processed as in this section; the tests of Sections 5.2–5.4 examine the ratings obtained directly from the equations, before this processing.

---

## 5 Results

This section first checks the basis of the calculation (Section 5.1) and then tests whether our method measures more accurately than the arena's formula (Sections 5.2–5.5). It then gives the ranking and the pairwise comparisons (Section 5.6), and finally discusses luck in the ratings of the daily leaders, the number of hanchan needed to separate two accounts, and the ranking under other scoring rules (Sections 5.7–5.9).

### 5.1 Basic checks and the effect of removing luck

**Shuffle.** Removing luck presupposes a uniform shuffle. The records of 13–31 December contain 131 million events decided by chance. We divided them into many cells by situation and kind of tile, kept the 3,825 cells with an expected variance of at least 5, compared the number of occurrences in each cell with the number expected from the probabilities, and expressed the difference in standard deviations. These values have an average of 0.002 and a standard deviation of 1.003, almost the same as the 0 and 1 expected under a uniform shuffle; 16 of them exceed 3 in absolute value (10.3 expected) and 1 exceeds 4 (0.2 expected). This check found no sign that the shuffle is not uniform.

**Points.** Apart from yakuman there were 3,252,247 wins in the evaluation period. We recomputed the points from the tiles, and they agree with the record in every case.

**Average of the amount removed.** There are 295 accounts with at least 1,000 regular hanchan. For each of them we divided the average luck removed per hanchan by its standard error. The 295 results have a standard deviation of 0.95, and 4.1% of them exceed 1.96 in absolute value; without bias, these figures should be close to 1 and 5%. They show no bias. An overall check of this kind, however, cannot rule out that particular styles of play are affected.

*Table 2. Variance of the result of one hanchan after luck is removed, as a percentage of the original. The result of a hanchan is the score, among equally strong players, of the rank in which the account finished (Section 2.2), minus the average of the account. For the ura-dora indicators, both columns use the same result.*

| Luck removed | Networks trained on AI records | Networks trained on human records |
|---|---:|---:|
| Which player received which starting tiles | 97.64 | 97.52 |
| Dora and kan-dora indicators | 99.65 | 99.64 |
| Draws | 56.35 | 56.77 |
| Ura-dora indicators | 97.25 | 97.25 |
| All four | 50.88 | 51.19 |

After all four kinds of luck are removed, only about half of the variance remains (Table 2). In terms of variance, 1,000 hanchan now give the precision for which about 1,970 hanchan were needed before. Most of the reduction comes from draws. In the set trained on human records, the network that estimates the final ranks learned from 20 million hands; in the set trained on AI records it learned from only 3.81 million, yet the remaining variance is slightly smaller, by 0.31 percentage points (95% margin of error ±0.07). The difference is small, which shows that luck can be removed equally well with AI records alone. For the same hanchan, the two sets of networks also compute similar luck, with a correlation of 0.96. Apart from this comparison and one check in Section 5.6, the networks trained on AI records are used for all hanchan of the evaluation period.

### 5.2 Comparison of two measurements of the same account

If a method measures accurately, two measurements of the same account should be close. We divided the 360,641 regular hanchan at random into two halves, estimated strength once from each half, and repeated this four times. The 228 accounts with at least 2,000 regular hanchan form 25,878 pairs.

*Table 3. Two measurements from regular hanchan divided at random into two halves, averaged over four divisions. “Luck removed only” and “versions separated only” are each one part of our method, listed separately to show what each contributes; except for the arena's formula, all columns also estimate the effect of seats.*

| | Arena's formula | Luck removed only | Versions separated only | Our method |
|---|---:|---:|---:|---:|
| Average difference between the two results for the same account (points) | 16.90 | 11.95 | 17.07 | 12.01 |
| Pairs of accounts ordered differently | 14.53% | 10.27% | 13.87% | 9.89% |
| The same, both accounts with at least 10,000 hanchan (465 pairs) | 10.27% | 7.31% | 9.95% | 7.10% |
| Ratio of the actual differences to the stated error | 1.02 | 1.00 | 1.02 | 1.00 |

The two results for the same account differ by 16.90 points on average with the arena's formula and by 12.01 points with our method, a reduction of 29% (Table 3). Figure 2a shows the distribution of the difference between the two results over the 228 accounts; the curve of our method is more concentrated near zero. The share of pairs ordered differently falls from 14.53% to 9.89%; even among the 31 accounts with at least 10,000 hanchan, it falls from 10.27% to 7.10%. The last row of Table 3 tests whether the error that each method states can be trusted: the difference between the two results of each account is divided by its standard error, and the standard deviation of these values is computed, which should be close to 1 if the stated error is right. It is close to 1 for all four methods.

The reduction comes mainly from removing luck. When luck is removed in addition to separating versions, the share of pairs ordered differently falls from 13.87% to 9.89%; when versions are separated in addition to removing luck, it falls only from 10.27% to 9.89%, and the difference between the two results does not shrink. This may be because a random division spreads the hanchan of every version roughly evenly over the two halves, so that both halves are affected alike. To see the effect of separating versions, the hanchan have to be divided by time (Section 5.4).

![Figure 2](figures/fig2_repeatability.png)

*Figure 2. (a) Distribution of the difference between two results for the same account when the regular hanchan are divided at random into two halves, four divisions pooled; the curves are smoothed (Gaussian kernel, bandwidth 4 points). (b) Share of pairs of accounts ordered differently. The first two rows compare two random halves; the last two compare the result of one of ten parts with that of the other nine (Section 5.3).*

### 5.3 Comparison of the results of few and of many hanchan

That two measurements of the same account are close does not yet show that they are accurate. A method that never looked at the records and gave the same ratings every time would also agree with itself perfectly. A standard of comparison is therefore needed. True strength cannot be known, but it can be approximated with many more hanchan. We divided the regular hanchan at random into ten parts. Nine of them are used to estimate strength with the arena's formula, and the result serves as the **reference**; each method is then applied to the remaining part, and we see which comes closer to the reference. Each of the ten parts takes this role once. The two sides share no hanchan, and the reference is itself computed with the arena's own formula. The division into versions used the records of the whole period; this point is discussed in Section 6.3.

The reference has an error of its own. We therefore look first at **clearly separated** pairs, that is, pairs of accounts whose difference in the reference exceeds 2.576 times its own standard error; if two accounts were in fact equally strong, a difference this large would occur with a probability of only about 1%. The ten rounds give 258,780 comparisons, of which 145,087 meet this condition; they involve 16,362 different pairs of accounts.

*Table 4. Results from one of ten parts, compared with the reference. The columns have the same meaning as in Table 3. In the third row, the error of the reference itself has been subtracted, assuming that it is unrelated to the error being tested.*

| | Arena's formula | Luck removed only | Versions separated only | Our method |
|---|---:|---:|---:|---:|
| Clearly separated pairs in the opposite order to the reference | 6.99% | 3.98% | 6.45% | 3.63% |
| All pairs in the opposite order to the reference | 20.19% | 16.82% | 19.69% | 16.40% |
| Difference in rating from the reference (points, root mean square) | 29.0 | 21.2 | 30.0 | 21.5 |
| Accounts closer to the reference than with the arena's formula (of 228) | — | 201 | 87 | 197 |

Among clearly separated pairs, 6.99% are in the opposite order to the reference with the arena's formula and only 3.63% with our method, a reduction of nearly one half (Table 4, Figure 2b); our method does better than the arena's formula in every one of the ten parts. For 197 of the 228 accounts, the rating given by our method is closer to the reference. Here, too, the improvement comes mainly from removing luck: when luck is removed in addition to separating versions, the share in the opposite order falls from 6.45% to 3.63%, and removing luck without separating versions already brings it down to 3.98%. In terms of the difference in rating from the reference, separating versions brings no further improvement (21.2 points with luck removed only, 21.5 points with our method). It should be noted that these shares count comparisons. Pairs that are far apart are included in almost every round and therefore account for most of the comparisons. If each of the 16,362 pairs is given the same weight, the share is 14.5% with the arena's formula and 8.2% with our method.

**The strongest accounts.** The test above hardly touches the strongest accounts. In all rounds together, the accounts ranked in the first 30 of the reference give 4,350 comparisons among themselves, of which only 2 are clearly separated. If clear separation is not required, both methods disagree with the reference in nearly half of the comparisons, 45.2% for the arena's formula and 47.5% for our method. These accounts are too close in strength to be told apart with one tenth of the hanchan, and the reference itself cannot put them in order.

We therefore made another test that gives the leading accounts more hanchan. Two of the ten parts are used to select the accounts ranked highest by the arena's formula; the other eight parts are divided into two halves, strength is estimated once from each, and we see whether the two orders are opposite. This is repeated in rotation five times. With 10 accounts selected, the share of pairs ordered differently is 44.4% with the arena's formula and 42.7% with our method (225 comparisons each), and no difference is visible. With 30 accounts selected, it is 34.9% and 29.7% (2,175 comparisons each); with 50, it is 32.1% and 26.2% (6,125 comparisons each). Within the first 30, the results of our method are thus already more stable (better in four of the five rotations and equal in one); within the first 10, no difference can be seen yet.

### 5.4 Tests with two halves divided by time and by luck with dora

**Two halves by time.** Dividing the hanchan at random into two halves has a shortcoming: an error that affects both sides alike does not show. The error caused by replaced weights may be of this kind, so the hanchan also have to be divided by time. We divided the evaluation period into the first half of the month (2–16 December) and the second half (17–31 December). There are 43 accounts for which no replacement of weights was detected and which played at least 800 regular hanchan in each half of the month. If their strength did not change, the results of the two halves should be close. For this test, only these 43 accounts are each divided into an earlier and a later part, and the equations are solved together with the other accounts; the other accounts are handled as each method normally handles them. In the comparison, the average change of the 43 accounts between the two parts is subtracted first, and the absolute values of what remains are then averaged.

For the same account, the results of the two halves of the month differ by 16.3 points on average with the arena's formula, 13.3 points with luck removed only, 13.6 points with versions separated only, and 9.4 points with our method. The difference is 7.0 points smaller with our method than with the arena's formula (computed before rounding); resampling these 43 accounts gives a 95% interval of 3.1 to 10.9 points for this reduction, which does not take into account that the accounts meet at the same tables. With luck removed only, the actual differences are 1.27 times the stated error, which is more than the error can explain, although this figure alone does not show why; when versions are separated as well, this ratio falls to 0.82, so that the actual differences are even somewhat smaller than the stated error.

Changes among the opponents can explain this result, although it cannot be established that they are the only cause. The arena's formula assumes that every opponent stays the same for 30 days. If an opponent puts in stronger weights in the middle of the month, the arena's formula gives it only one strength, averaged over the month. In the first half of the month the opponent is in fact weaker, so the accounts at its table benefit and may be rated too high; in the second half it is in fact stronger, so the accounts at its table suffer and may be rated too low. An account can therefore have different ratings in the two halves of the month even if it did not replace its own weights. Appendix A.3 gives the size of this effect.

**Two halves by luck with dora.** In another test, no neural network is needed to form the groups. The number of dora that an account receives in the deal and by drawing during a hanchan (including red fives; each tile is counted once, and only if it was already dora when received), minus the number expected from the probabilities, is its luck with dora in this hanchan. We divided the hanchan of each account by this number into a luckier and a less lucky half, which differ by 5.5 dora per hanchan on average. Both halves were played by the same programs, so the strengths measured should not differ much. With the arena's formula, the luckier half is rated 82.2 points higher than the less lucky half (95% margin of error ±3.2 points); with our method, it is rated 6.9 points higher (±2.5 points). The remaining 6.9 points may be luck that the networks did not detect, and part of them may arise because the versions are represented in different proportions in the two halves.

### 5.5 Test of the stated confidence in simulated leagues

For any two accounts, our method states which is the stronger and with what confidence. To test whether this confidence is reliable, true strength has to be known beforehand, which is possible only in a simulation. The simulated leagues keep the schedule of the 360,641 regular hanchan: who meets whom, how many hanchan are played and who takes which seat are the same as in reality, the dates of replacement are those inferred in Section 4.3, and only the strength of every account is set by us. For accounts that replaced their weights, the difference between before and after is set according to the estimates from the real data. Ranks are generated by the Plackett–Luce model, and luck makes up a share of their variance close to that in the real data (the luck is generated from a positive stable distribution; see Kanter, 1975). In the simulation, the dates of replacement and the luck of every hanchan are known. This test therefore examines the calculation of errors and confidence; it does not examine the inference of the dates or the estimation of luck.

So that the conclusions do not rest on a single situation, we set up three situations and simulated 20 leagues in each. In the first, the strengths of the accounts are a set of possible true strengths drawn in the way of Section 4.5. In the second, an account is chosen at random and its strength is set 10 points above that of the previously strongest account. In the third, the strengths of the 30 strongest accounts are all moved close to their average, so that they differ by only about 1 point.

![Figure 3](figures/fig3_calibration.png)

*Figure 3. Stated confidence and actual accuracy, 60 simulated leagues pooled; each point is the average of one group. (a) Which of two accounts is the stronger; the points of the two methods almost coincide. (b) Whether an account is the strongest; n is the number in the group. On the grey line, the stated confidence agrees exactly with reality.*

In these simulated leagues, the stated confidence about which of two accounts is the stronger is reliable on the whole (Figure 3a): in the group with an average stated confidence of 75%, 75% are correct, and in the group with an average of 97%, 97% are correct. The 95% intervals are also roughly reliable: they should contain the true strength in 95% of the cases and do so in 94.1%; among the 30 strongest accounts it is 90.9%, so they are slightly too narrow. From the same hanchan, our method puts 94.6% of the pairs of accounts in the right order, and the arena's formula 92.4% (ordered by the ratings before the processing of Section 4.5); the confidence reaches 95% for 78.0% of the pairs with our method and for 68.8% with the arena's formula.

The question of which account is the strongest was tested in the same way. In each league we took the account that our method considered most likely to be the strongest. The stated probability was 35% on average, and this account was in fact the strongest in 37% of the leagues. If accounts are listed in decreasing order of this probability until the probabilities add up to 95%, the list has 15 accounts on average with our method and 21 with the arena's formula. With either method, the list contained the strongest account in 55 of the 60 leagues (92%); of the 20 leagues in each of the three situations, it did so in 19, 20 and 16. In other words, when the strongest accounts are almost equally strong, the list is most likely to miss the one that is truly the strongest.

Figure 3b groups all accounts of the 60 leagues by the stated probability; an account is counted once in every league. In the group with a stated probability of about 16% there are 121 accounts, of which 12 (10%) were in fact the strongest; in the group with about 47% there are 31 accounts, of which 19 (61%) were in fact the strongest. Neither group is large, so the probability that an account is the strongest can only be taken as an approximate figure.

The probabilities of belonging to the top ten are stated too high. Among the accounts with a stated probability between 80% and 95%, the first two situations give a stated average of 88%, and 81% did belong to the top ten (75 of 93); the third situation gives a stated average of 86%, and only 35% did (11 of 31). When the 30 strongest accounts are almost equally strong, who belongs to the first ten depends on differences of about 1 point, whereas the error of a rating is far larger than 1 point, and in this case such a high probability should not be given.

### 5.6 Ranking and pairwise comparisons of the 214 accounts

There are 214 accounts on the arena's board of 31 December. Figure 4 shows the first 20 by our method. Table 5 gives further data for the first ten.

![Figure 4](figures/fig4_ranking.png)

*Figure 4. The first 20 accounts by our method, 2–31 December 2026. Dots and bars are our ratings and their 95% posterior intervals (“margin of error” in the legend); diamonds are the ratings published by the arena. The number in parentheses after a name is the number that the arena gives the account. The three columns on the right are the rank on the arena's board, our range of ranks, and the probability of belonging to the top ten (the ten strongest accounts).*

*Table 5. The first ten accounts. “Luck” is the amount by which the rating falls when luck is removed and the effect of seats is taken into account; a positive number means that the rating falls. The effect of seats is less than 0.2 points for each of these ten accounts, so a value close to zero does not show whether an account was lucky or unlucky. The column is the difference between two calculations that both separate versions, whereas the rating published by the arena does not separate them, so the column does not equal the difference between the two ratings in Figure 4.*

| Rank | Account | Hanchan | Versions | Rating | Luck (points) | Probability of being the strongest |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Miai C | 10,936 | 3 | 1893.2 | 0.0 | 7.2% |
| 2 | Tensei | 8,653 | 3 | 1893.0 | +5.6 | 8.2% |
| 3 | Epsilon-Prism u4 | 16,925 | 6 | 1892.9 | −0.1 | 4.0% |
| 4 | Miai H | 6,330 | 3 | 1892.6 | −3.4 | 10.3% |
| 5 | mayumi | 5,558 | 1 | 1892.3 | +11.4 | 10.2% |
| 6 | KAI-M2 | 2,907 | 2 | 1890.2 | −17.7 | 12.5% |
| 7 | Epsilon-Prism Balance | 3,250 | 4 | 1889.0 | −0.1 | 9.1% |
| 8 | Mushin | 8,508 | 4 | 1888.5 | +9.0 | 2.2% |
| 9 | pxr_7M_latest | 8,362 | 1 | 1887.9 | +1.5 | 1.9% |
| 10 | Cynefin-1.0-귤청 | 4,230 | 1 | 1885.8 | −12.4 | 3.2% |

At present no account can be said to be the strongest. The ratings of the first five differ by less than 1 point, and in the pairwise comparisons of Table 6 no pair among them reaches a confidence of 95%, so they cannot be put in order. The account most likely to be the strongest is KAI-M2, in sixth place, with a probability of only 12.5%; it played 2,907 hanchan and has a larger error than any of the first five, so that both higher and lower ranks are quite possible for it. The probability of belonging to the top ten is highest for Epsilon-Prism u4 (92%), Miai C (90%), Tensei (86%), Miai H (81%) and mayumi (79%). The simulations of Section 5.5 show that figures of this kind can be too high, so they say only that these accounts are near the front. If a list is made as in Section 5.5 so that the probabilities add up to 95%, our method needs 17 accounts and the arena's formula 24.

In the 10,000 sets of possible true strengths, the strongest account is 12.6 points above the tenth strongest (median; between 7.3 and 20.3 points in 90% of the cases) and 27.0 points above the thirtieth strongest. The ratings of the 1st and the 10th account in Table 5 differ by only 7.4 points. The two figures differ because they are computed differently: for the 12.6 points, the strongest and the tenth strongest account are found within each set and subtracted, and the median of the 10,000 differences is taken, where the two accounts may be different in every set; the 7.4 points are the difference between the ratings of two fixed accounts in Table 5.

**Pairwise comparisons.** A rank says only which account is in front; it does not say with what confidence the account in front is the stronger. To find out which of two accounts is the stronger, the two should be compared directly. The 214 accounts on the board form 22,791 pairs, and for every pair we computed which is the stronger and with what confidence. Table 6 gives the results among the first ten, Figure 5 those among the first 30, and all results are in the code repository.

*Table 6. Pairwise comparisons among the first ten. Each cell is the confidence (%) that the account in the row is stronger than the account in the column; the columns are numbered by rank.*

| Rank | Account | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Miai C | — | 51.3 | 52.1 | 53.1 | 54.9 | 62.3 | 68.3 | 75.9 | 78.8 | 81.8 |
| 2 | Tensei | 48.7 | — | 50.7 | 52.0 | 53.8 | 61.3 | 66.6 | 73.8 | 76.0 | 79.9 |
| 3 | Epsilon-Prism u4 | 47.9 | 49.3 | — | 51.6 | 53.5 | 61.4 | 67.7 | 76.3 | 79.0 | 82.1 |
| 4 | Miai H | 46.9 | 48.0 | 48.4 | — | 51.4 | 59.1 | 64.3 | 69.8 | 72.9 | 77.3 |
| 5 | mayumi | 45.1 | 46.2 | 46.5 | 48.6 | — | 57.5 | 64.1 | 68.9 | 71.5 | 76.5 |
| 6 | KAI-M2 | 37.7 | 38.7 | 38.6 | 40.9 | 42.5 | — | 54.4 | 56.4 | 59.4 | 65.6 |
| 7 | Epsilon-Prism Balance | 31.7 | 33.4 | 32.3 | 35.7 | 35.9 | 45.6 | — | 52.1 | 54.5 | 61.9 |
| 8 | Mushin | 24.1 | 26.2 | 23.7 | 30.2 | 31.1 | 43.6 | 47.9 | — | 54.0 | 61.5 |
| 9 | pxr_7M_latest | 21.2 | 24.0 | 21.0 | 27.1 | 28.5 | 40.6 | 45.5 | 46.0 | — | 59.5 |
| 10 | Cynefin-1.0-귤청 | 18.2 | 20.1 | 17.9 | 22.7 | 23.5 | 34.4 | 38.1 | 38.5 | 40.5 | — |

Table 6 is read along the rows. The first row, for example, shows that the confidence that Miai C is stronger than Tensei, in 2nd place, is 51.3%, than KAI-M2, in 6th place, 62.3%, and than Cynefin-1.0-귤청, in 10th place, 81.8%. The closer the confidence is to 50%, the harder it is to say which of two accounts is the stronger. In this paper, two accounts count as separated only if the confidence reaches 95%. There are 45 pairs among the first ten. The pair with the highest confidence is Epsilon-Prism u4 and Cynefin-1.0-귤청, and even there the confidence that the former is the stronger is only 82.1%; not one pair is separated. Which of these ten accounts comes before which therefore cannot be determined at present.

![Figure 5](figures/fig5_pairwise.png)

*Figure 5. Pairwise comparisons among the first 30. Each cell is the confidence (%) that the account in the row is stronger than the account in the column; only whole numbers are shown, always rounded towards 50, so every cell that shows 95 or 5 is a separated pair. Blue means that the account in the row is more likely to be the stronger, orange that the account in the column is; the darkest cells mark a confidence of at least 95%. The three columns on the right give the results of comparing the account with each of the other 213 accounts on the board: “stronger than” and “weaker than” are the numbers with a confidence of at least 95%, and “not separated” is the number below 95%.*

When the range is extended to the first 30, some pairs are separated; they are the darkest cells in Figure 5. They number 65 of the 435 pairs, and 60 of them are between the first ten and accounts from 21st place downwards. Miai C is separated from every account from 21st place downwards; among the accounts in 2nd to 20th place, it is separated only from Hydra-7.1.1, in 18th place.

Overlapping intervals do not mean that two accounts cannot be separated. In Figure 4, the intervals of Miai C and Hydra-7.1.1 overlap in part, yet the confidence that Miai C is the stronger reaches 97.4%. Conversely, different ranks do not mean that two accounts are separated. For two accounts in adjacent ranks, the median confidence that the higher-ranked one is the stronger is only 52.5%; of the pairs at most 5 ranks apart, only 10% are separated, of those 21 to 30 ranks apart 53%, of those 31 to 50 ranks apart 92%, and of those more than 50 ranks apart all. When a board is read, two accounts should therefore be compared directly, and not by their ranks or margins of error alone.

Different models of the same program can be compared in the same way. The confidence that Miai C is stronger than Miai H is 53.1%, and that it is stronger than Miai B, in 15th place, 83.4%; neither pair is separated (for the effect of the scoring rule, see Section 5.9).

**All accounts.** The three columns on the right of Figure 5 show how many of the other 213 accounts on the board an account can be separated from. For each of the first ten, there are at least 181 opponents for which, compared one by one, the confidence that it is the stronger reaches 95%; in the opposite direction, no account reaches 95% against any of them. Over all 22,791 pairs, our method can separate more than the arena's formula: the confidence reaches 95% for 80.7% of the pairs with our method and for 72.1% with the arena's formula. For a single account, the median number of opponents it cannot be separated from falls from 68.5 with the arena's formula to 48. The median 95% margin of error of a rating falls from ±20.4 to ±14.6 points (computed from the ratings before the processing of Section 4.5), and it becomes smaller for 213 of the 214 accounts. We also replaced several choices in the calculation one at a time and calculated again: networks trained on human records, no separation of versions, hanchan with a disconnection or penalty left out, ura-dora not removed, and replacements inferred from the first turns only. Whichever of these choices is replaced, at least 9 of the original first ten accounts remain in the first ten.

### 5.7 Luck in the ratings of the daily leaders

The arena publishes its board once a day. There are 28 boards from 4 to 31 December, and seven different accounts were in first place. For each of these days we repeated the estimation with the 30-day window and the list of accounts that the arena used on that day. Hanchan before 2 December had been used to train the networks, so the same networks cannot be used to remove luck from them. For the hanchan of 6 November to 1 December we therefore used the networks trained on human records, and from 2 December onwards the networks trained on AI records as before. Luck was not computed for the hanchan of 5 November, which affects only the board of 4 December.

![Figure 6](figures/fig6_daily_leaders.png)

*Figure 6. The leaders of the arena's daily board. (a) Luck of the account in first place, with the same meaning as in Table 5, computed over the 30 days used for the board of that day. (b) The share of resamplings in which it is first, as published by the arena, and our estimate of the probability that it is in fact the strongest.*

*Table 7. Accounts that led the arena's daily board, under the names they had on the day they led. “Luck” has the same meaning as in Table 5; the effect of seats in it does not exceed 0.3 points. All quantities are computed over the 30 days used for the board of that day and are averaged for accounts that led on more than one day.*

| Account | Days in first place | Luck (points) | Share of resamplings in first place, published by the arena | Probability that it is in fact the strongest, estimated here |
|---|---:|---:|---:|---:|
| Miai B | 14 | +15.3 | 27% | 12% |
| KAI-Neptune | 5 | +27.1 | 23% | 2% |
| mayumi | 4 | +12.2 | 22% | 12% |
| 十四代 | 2 | +21.2 | 20% | 5% |
| はじけるv0.1 | 1 | +30.0 | 23% | 5% |
| Mushin | 1 | +6.3 | 25% | 19% |
| new_1 | 1 | +5.2 | 58% | 59% |

Estimated again over the 30 days of each board, with luck removed and the effect of seats taken into account, the ratings of all seven accounts on the days they led are lower, by at least 5.2 points and at most 30.0 points, with an average of 17.2 points over the 28 days (Figure 6a, Table 7). The boards of two consecutive days share 29 of their 30 days, so the results of these 28 days cannot be counted as 28 independent pieces of evidence. It is no surprise that the leaders had positive luck: when several accounts are close in strength, the one that comes out in front is naturally more often one that was lucky. But the amount is large: an average of 17 points is more than the gap of 12.6 points estimated between the strongest and the tenth strongest account at the end of the month. The arena also publishes the share of its 1,000 resamplings in which the leader is first, 26% on average; our estimate of the probability that the leader is in fact the strongest is 11% on average (Figure 6b). The two figures do not mean quite the same thing: the former says how often the account is first when the results are resampled, the latter how likely it is that its true strength is the highest.

Among the seven accounts, new_1 is a different case. On 4 December it had 14,877 hanchan within the 30 days and was in 33rd place. It stopped playing after 26 November; its earlier hanchan then left the 30-day window day by day, and its rating rose on the whole. On 23 December it played another 316 hanchan. On that day it had 2,023 hanchan within the 30 days and rose to first place (Figure 7), and the share of resamplings in which it was first, as published by the arena, was 58% (Table 7).

There are two possible reasons for the rise. One is that with fewer hanchan the error became larger and the account rose by chance; the other is that the hanchan that left the window belonged to earlier, weaker versions and those that remained to later, stronger ones. From its play we inferred that it replaced its weights on 22, 23 and 26 November. When the 512,920 hanchan of 6 November to 31 December are taken together (luck was not computed for earlier hanchan) and its versions are estimated separately, the three versions from 22 November onwards are, taken together, 67 points stronger than the version before them (95% margin of error ±19 points). This result supports the second reason; how much of the rise came from the change of version cannot yet be determined. On the day it took first place, its luck was only 5.2 points, and our estimate of the probability that it was the strongest is 59%, close to the figure published by the arena. From then until 31 December it did not play again; on 24 December it left the board because it had fewer than 2,000 hanchan within the 30 days.

![Figure 7](figures/fig7_window.png)

*Figure 7. Rating and number of hanchan of the account new_1. The upper panel shows the rating published by the arena; the band is the 95% interval published by the arena, and the numbers are ranks. The lower panel shows the number of hanchan within the 30-day window.*

### 5.8 Number of hanchan needed to separate two accounts

How many hanchan two accounts have to play before it is clear which is the stronger depends on the size of the error of a rating. With luck removed, when the rating of an account is estimated from $`n`$ hanchan, its error has a standard deviation of about $`491/\sqrt{n}`$ points. The figure 491 is obtained as follows: for every account with only one version, the error is multiplied by the square root of the number of hanchan, and the median of these products is taken. If two accounts are chosen in advance and play $`n`$ hanchan each, the ratings measured must differ by at least $`1.96 \times 491 \times \sqrt{2/n}`$ points before the gap can be regarded as more than chance: if the two accounts were equally strong, a gap this large would occur with a probability of only 5%. This is the usual two-sided test at the 5% level for a pair chosen in advance; its standard differs from that of Section 5.6, which asks whether the confidence reaches 95%.

The strongest and the tenth strongest account are estimated to be 12.6 points apart. If two accounts really were 12.6 points apart, each would have to play about 11,700 hanchan for an even chance of separating them; if they were only 3 points apart, the same chance would require about 206,000 hanchan each. The account that played most in the evaluation period played 19,706 hanchan in 30 days. Without the removal of luck, about twice as many hanchan would be needed. This calculation assumes that strength never changes, and it does not consider that the results of two accounts are related when they meet at the same table.

### 5.9 The ranking under other scoring rules

How strong a program is depends on the scoring rule by which it is judged, that is, on how many points each of the four ranks receives. The arena's rating puts most weight on avoiding fourth place (Section 2.2), whereas the participating programs were trained with different scoring rules. Miai (Fan et al., 2026) has published the scoring rules with which its models were trained: model A chases first place, model B balances the ranks, and model C avoids last place; model H has the same scoring rule as C but was also fine-tuned on human records (Miai, n.d.-a). RiichiLab has accounts named after models B, C and H, which are well suited to show the role of the scoring rule. This paper assumes that they use the models they are named after, but this cannot be verified day by day.

*Table 8. Gain from each step up in rank under several scoring rules, as a percentage of the whole gain from fourth to first place (because of rounding, the sum need not be 100). The scores of Miai and Mahjong Soul also contain a small part from the final points, which is not included in the table.*

| Scoring rule | Fourth to third | Third to second | Second to first |
|---|---:|---:|---:|
| Arena's formula (equally strong players) | 55 | 27 | 18 |
| Miai, models C and H | 60 | 20 | 20 |
| Miai, model B | 33 | 33 | 33 |
| Miai, model A | 20 | 20 | 60 |
| Tenhou, Phoenix room, 7-dan | 60 | 20 | 20 |
| Tenhou, Phoenix room, 10-dan | 67 | 17 | 17 |
| Mahjong Soul, Jade Room, Saint 1 | 63 | 19 | 19 |
| Mahjong Soul, Throne Room, Saint 1 | 61 | 19 | 19 |

If only ranks are scored, the order of strength is determined by the proportions of these three steps (Table 8; for the rank points, or PT, of Tenhou and Mahjong Soul, see C-EGG, n.d., and “Quèhún májiàng,” n.d.). RiichiLab plays by the rules of Tenhou, whereas its daily rating is computed from the model of Section 2.2 and does not use the rank points of Tenhou. The arena's formula, the rank points of Tenhou and those of Mahjong Soul at Saint 1 all put most weight on avoiding fourth place; they are close to the scoring rule of model C and further from that of model B. Mahjong Soul at Saint 1 leans in this direction even somewhat more than the arena's formula.

We rescored the 360,641 regular hanchan under each of these scoring rules. How the players play and who meets whom stay the same; only the scoring changes. As before, luck is removed, versions are separated and the effect of seats is estimated, but the model of Section 2.2 is replaced by a linear model, which gives for every account how much more than average it scores per hanchan at a table with three average opponents (Appendix A.7). The processing of Section 4.5 is not applied here, and the hanchan used differ slightly from those of Table 5, so the ranks are not exactly the same.

*Table 9. How much more often than the average of the 214 accounts on the board (weighted by hanchan) the three Miai accounts finish in each rank, in percentage points. Luck has been removed, and seats and the strength of opponents have been taken into account; the figures after ± are 95% margins of error.*

| | Model B (2,239 hanchan) | Model C (10,834 hanchan) | Model H (6,282 hanchan) |
|---|---:|---:|---:|
| First | +4.8 ± 1.4 | +3.3 ± 0.6 | +4.0 ± 0.8 |
| Second | +1.2 ± 1.4 | +1.9 ± 0.6 | +3.0 ± 0.8 |
| Third | −1.9 ± 1.4 | +0.6 ± 0.6 | −2.2 ± 0.8 |
| Fourth | −4.1 ± 1.3 | −5.9 ± 0.6 | −4.9 ± 0.8 |

Model B finishes fourth more often than model C, by 1.8 percentage points (95% margin of error ±1.4), and also finishes first more often, by 1.4 percentage points (±1.5); model C finishes third more often than model B, by 2.5 percentage points (±1.5) (Table 9). This agrees with the scoring rules of the two models: C has fewer fourth places and also fewer first places. The difference in first places does not yet exceed its error.

*Table 10. The same hanchan under different scoring rules. Ranks are those of the three accounts among the 214 accounts; “C minus B” is the difference in average score per hanchan, in the unit of each scoring rule; the figures after ± are 95% margins of error, which are 1.96 times the standard error. The last column is computed with the normal distribution from the difference divided by its standard error, not in the way of Table 6.*

| Scoring rule | Rank of B | Rank of C | Rank of H | C minus B | Confidence that C is the stronger |
|---|---:|---:|---:|---:|---:|
| Score of the arena's formula (equally strong players) | 16 | 4 | 2 | +0.009 ± 0.022 | 79.9% |
| Tenhou, Phoenix room, 7-dan | 16 | 3 | 4 | +1.4 ± 2.6 | 85.5% |
| Tenhou, Phoenix room, 10-dan | 18 | 3 | 6 | +2.2 ± 3.2 | 91.3% |
| Mahjong Soul, Jade Room, Saint 1 | 20 | 3 | 4 | +2.9 ± 4.5 | 89.6% |
| Mahjong Soul, Throne Room, Saint 1 | 20 | 3 | 4 | +2.8 ± 4.6 | 88.1% |
| Miai, model B (balancing the ranks) | 9 | 13 | 1 | −0.1 ± 1.1 | 44.0% |
| Miai, model A (chasing first place) | 5 | 17 | 6 | −0.5 ± 1.0 | 17.5% |

Under the arena's formula, the rank points of Tenhou and those of Mahjong Soul at Saint 1, C is always ranked ahead of B, with a confidence of 80% to 91% that C is the stronger (Table 10). Under the scoring rule of B itself, the two cannot be separated; under the scoring rule that chases first place, B scores higher. But B has relatively few hanchan, and none of the seven differences in the table exceeds its error, so these results only show a tendency and are not conclusive.

The lead of C over B on RiichiLab agrees with the results recomputed under scoring rules that put most weight on avoiding fourth place. The rank points of Mahjong Soul at Saint 1 also put most weight on avoiding fourth place, so C is still ahead when the rank points of Mahjong Soul are used. If the gains for first to third place in the Jade Room are kept and only the penalty for fourth place is changed, the two accounts score equally when the penalty is about 63 PT (including the placement bonus); with any larger penalty, C is ahead. At Saint 1 the penalty is 225 PT. Computed from the 505,502 regular hanchan of 6 November to 31 December, this limit is about 97 PT. The two calculations share some of their hanchan, and their results still differ considerably, which shows that the limit is only an approximate figure.

C and H cannot be separated. H was fine-tuned to gain an advantage against human opponents, whereas all opponents in the hanchan used here are programs, so these results cannot show how strong it is at a table of human players.

Over all 214 accounts, the ranking hardly changes under the rank points of Tenhou or Mahjong Soul: compared with the score of the arena's formula, the rank correlations are all above 0.998, and 9 or 10 of the first ten accounts are the same. Under the scoring rule that chases first place, only 3 of the first ten are the same. Compared directly with the ranking of Section 5.6, the four kinds of rank points of Tenhou and Mahjong Soul all give correlations of about 0.99, with 8 or 9 of the first ten accounts the same; this also includes the difference caused by the different method of calculation. These calculations change only the scoring. The opponents are still the programs of the arena, and the players did not adapt their play to the scoring rule, so the results cannot show how these programs would rank if they really played on Tenhou or Mahjong Soul.

---

## 6 Discussion

### 6.1 Meaning of the results

On the same hanchan, the results with luck removed are more stable than those of the arena's formula and closer to the result obtained from nine times as many hanchan. This conclusion does not require the true strength of the accounts to be known. That the amount removed is zero on average is guaranteed by the uniform shuffle and the exact probabilities (for the conditions see Appendix A.1), and the standard of comparison is given by the arena's own formula.

The effect of replaced weights becomes clear only when the hanchan are divided by time. This shows that the errors of a leaderboard are not all random: when an opponent has changed and the calculation treats it as unchanged, the ratings of other accounts may be shifted in one direction. If this situation persists, the shift may not disappear however many hanchan are played.

What the removal of luck can achieve is also limited. The strongest accounts are so close in strength that a month of play cannot put them in order, even with luck removed. First place on a given day only means that this account had the highest rating over the preceding 30 days, and part of the rating is luck. A board should therefore not be read by its ranks alone; the margins of error, the ranges of ranks and the confidence of comparisons between two accounts have to be read as well. The first two are already published by RiichiLab.

### 6.2 Recommendations for arenas of mahjong AI

1. **Publish complete records.** RiichiLab already does so, and the whole analysis of this paper depends on these records.
2. **Ask the authors of the programs to mark versions.** If the arena recorded a version number whenever a program replaces its weights, replacements would no longer have to be inferred from play, and ratings could be given for each version.
3. **Assign seats at random, or publish the rule by which seats are assigned.**
4. **List luck next to the rating.** The authors of the programs could then see how much of a rating came from luck.
5. **Publish pairwise comparisons.** Neither ranks nor margins of error say directly which of two accounts is the stronger. If the arena stated for every two accounts which is the stronger and with what confidence, the authors of the programs and the readers of the board could look it up directly.
6. **Use duplicate mahjong to separate the strongest programs.** In duplicate mahjong the same wall is used repeatedly while the four players take different seats in turn (Lu & Li, 2024; Tang et al., 2025); it can be used together with the removal of luck. The calculation of errors has to take into account the dependence caused by using the same wall repeatedly.

### 6.3 Limitations of this paper

1. **True strength cannot be known.** Neither the closeness of two measurements nor the closeness to the reference is a comparison with true strength. The reference also comes from the Plackett–Luce model, and if this model is biased, the reference has the same bias.
2. **The records of the whole period, including the hanchan later used for the tests, were used to divide the accounts into versions.** All results with versions separated in Sections 5.2–5.4 therefore presuppose that the versions have already been determined, and these versions were also used to select the 43 accounts of Section 5.4. The results with luck removed only in Sections 5.2 and 5.3 are not affected.
3. **Versions are inferred.** Replacements that changed the play very little may have been missed; a change in the settings of a program or in the mix of its opponents may also have been taken for a replacement of weights.
4. **A rating is an average over 30 days.** It is not the strength of the current version of a program.
5. **The strength of each version is expressed by a single number.** We divided the hanchan of each account into two halves by the strength of the opponents and estimated each half once. There are 148 accounts for which no replacement of weights was detected and which have at least 800 hanchan in both halves; on average, the rating measured against stronger opponents is 5.6 points lower than that measured against weaker opponents. The effect is clearest for the 20 weakest accounts: their rating against stronger opponents is 13.5 points lower on average, and the differences also vary from account to account by 2.13 times the error, compared with only 0.78 to 1.01 times for the 128 stronger accounts, which were divided into three groups by strength. For the weakest accounts, a single number may therefore not be accurate enough to express strength.
6. **Only what is decided by chance is removed.** Variation caused by the choices of opponents remains in the results.
7. **In the lower half of the board, the re-implemented formula differs from the ratings published by the arena** (Section 2.3).
8. **This paper mainly studies one month of four-player mahjong on one arena.** The rules of the tests were not registered in advance. Several tests were added in the course of the study, and so was the factor of 1.3 in Section 4.5.

---

## 7 Conclusion

This paper applied the method for removing luck to a public arena for mahjong AI and measured the strength of 214 accounts. Luck is removed inside the rating model of the arena itself; under the conditions of Appendix A.1, the strength measured is still the original one, while the variance of the rank score of one hanchan falls by 49%. When the regular hanchan are divided at random into two halves, the two measurements order 14.5% of the pairs among the 228 accounts with at least 2,000 regular hanchan differently with the arena's formula and 9.9% with our method; when one tenth of the hanchan is compared with the result of the other nine tenths, 7.0% of the clearly separated pairs are in opposite order with the arena's formula and 3.6% with our method. There are 43 accounts for which no replacement of weights was detected and which played at least 800 regular hanchan in each half of the month; when luck is removed and their opponents are separated into the time before and after a replacement, their ratings in the two halves of the month differ by only 9.4 points on average, against 16.3 points with the arena's formula. The neural networks behind the main results were trained entirely on records of hanchan between the programs of the arena, in only 28 minutes on a consumer graphics card.

For every two of the 214 accounts on the board, this paper states which is the stronger and with what confidence. The confidence reaches 95% for 72.1% of the pairs with the arena's formula and for 80.7% with our method; but not one pair among the first ten is separated yet, and it cannot be determined which account is the strongest. When a board of this kind is read, the ranks alone are therefore not enough: the margins of error of the ratings and the ranges of ranks have to be considered as well, and two accounts should be compared directly: which is the stronger, and with what confidence.

---

## Data and code availability

Records from 13 December 2026 onwards are published by [RiichiLab](https://riichi.dev/) under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence; earlier records can be downloaded from the research area of the arena, under the conditions of use given in Section 3. This paper uses results that were obtained by filtering, recomputing and aggregating the records, and it distributes no records. The code, the data of the figures and tables, the complete ranking of the 214 accounts and the results of all pairwise comparisons are in the code repository [riichiskill](https://github.com/feierbuqiu/riichiskill). The trained networks are not released. The code is released under the MIT licence; this paper and its figures and tables are released under the [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/) licence, and translations faithful to the original are permitted.

## Ethics statement

This paper analyses only hanchan between AI programs. Under the terms of the arena, the names, results and ratings of the programs are public. No hanchan of the arena in which human players took part were used, and no human player is assessed. The other set of networks, used for comparison and for the hanchan of 6 November to 1 December, was trained on human records for the earlier paper. The author does not know the operator of RiichiLab or the authors of the programs, nor do they know the author; the author does not collaborate with any of them and has no conflict of interest. This study received no funding or payment from anyone.

## Author contributions and use of AI tools

This study was conceived and directed by the author. The author selected the arena, posed the questions to be answered and made the key decisions on method: to measure long-run strength by the scoring rule of the arena itself, to separate a program before and after its weights were replaced, to train the networks from scratch on AI records, to set part of the hanchan aside for testing the results, and not to force an order on accounts that the error cannot separate. The author reviewed the results and the full text, decided what could be included, and takes responsibility for the entire content.

Claude (Opus 5.6 and Sonnet) by Anthropic wrote the programs, ran the analyses and drafted the manuscript; Codex (GPT-6.3 Astra) by OpenAI independently checked the main results, except for the simulated leagues, and took part in the revision.

---

## References

Andrews, I., Kitagawa, T., & McCloskey, A. (2024). Inference on winners. *The Quarterly Journal of Economics, 139*(1), 305–358. https://doi.org/10.1093/qje/qjad043

Burch, N., Schmid, M., Moravčík, M., Morrill, D., & Bowling, M. (2018). AIVAT: A new variance reduction technique for agent evaluation in imperfect information games. *Proceedings of the AAAI Conference on Artificial Intelligence, 32*(1), 949–956. https://doi.org/10.1609/aaai.v32i1.11481

C-EGG. (n.d.). *Onrain taisen mājan Tenhō: Manyuaru* [Online mahjong Tenhou: Manual]. Retrieved December 7, 2026, from https://tenhou.net/man/

Fan, Z., Chang, L., & Farina, G. (2026). *Riichi Mahjong AI Miai* (model v2612) [Computer software]. GitHub. https://github.com/nanomena/mikiri

feierbuqiu. (2026). *Measuring skill from game records in riichi mahjong: Provably unbiased luck correction, account-level inference, and blind tests on sealed data from two online platforms* (Version 1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24968709

Hunter, D. R. (2004). MM algorithms for generalized Bradley–Terry models. *The Annals of Statistics, 32*(1), 384–406. https://doi.org/10.1214/aos/1079120141

Joshy, V. (2024). OpenSkill: A faster asymmetric multi-team, multiplayer rating system. *Journal of Open Source Software, 9*(93), 5901. https://doi.org/10.21105/joss.05901

Kanter, M. (1975). Stable densities under change of scale and total variation inequalities. *The Annals of Probability, 3*(4), 697–707. https://doi.org/10.1214/aop/1176996309

Lu, Y., & Li, W. (2024). Mahjong AI competition: Exploring AI application in complex real-world games. *Proceedings of the Thirty-Third International Joint Conference on Artificial Intelligence*, 8733–8736. https://doi.org/10.24963/ijcai.2024/1020

Luce, R. D. (1959). *Individual choice behavior: A theoretical analysis*. Wiley.

Miai. (n.d.-a). *了解 Miai* [Understanding Miai]. Retrieved January 1, 2027, from https://riichi.miai.moe/understand

Miai. (n.d.-b). *更新日志* [Change log]. Retrieved January 1, 2027, from https://riichi.miai.moe/changelog

Mogstad, M., Romano, J. P., Shaikh, A. M., & Wilhelm, D. (2024). Inference for ranks with applications to mobility across neighbourhoods and academic achievement across countries. *The Review of Economic Studies, 91*(1), 476–518. https://doi.org/10.1093/restud/rdad006

nanomena. (2026). *Mikiri 2613* [Release notes, December 22, 2026]. GitHub. https://github.com/nanomena/mikiri/releases/tag/v2613

Ogami, T., Amano, K., & Tsuruoka, Y. (2024). MJ-DLVAT: A deep learning value assessment technique for mahjong. *2024 IEEE Conference on Games (CoG)*, 1–8. https://doi.org/10.1109/CoG60054.2024.10645601

Plackett, R. L. (1975). The analysis of permutations. *Applied Statistics, 24*(2), 193–202. https://doi.org/10.2307/2346567

Quèhún májiàng [Mahjong Soul]. (n.d.). In *Méngniáng bǎikē* [Moegirlpedia]. Retrieved December 4, 2026, from https://zh.moegirl.org.cn/雀魂麻将

RiichiLab. (n.d.-a). *Documentation*. Retrieved January 1, 2027, from https://riichi.dev/docs

RiichiLab. (n.d.-b). *Terms of service*. Retrieved January 1, 2027, from https://riichi.dev/terms

smly. (2026a). *RiichiEnv* (Version 0.4.12) [Computer software]. GitHub. https://github.com/smly/RiichiEnv

smly. (2026b). *Question about using RiichiLab game logs for non-commercial AI research and ML training* (Discussion 224) [Operator's reply in the discussion]. GitHub. https://github.com/smly/RiichiEnv/discussions/224

smly. (2026c). *Upcoming RiichiLab update — December 13, 2026 (protocol changes)* (Discussion 286) [Online discussion]. GitHub. https://github.com/smly/RiichiEnv/discussions/286

Tang, S.-C., Chen, J.-C., & Wu, I.-C. (2025). An efficient method for assessing the strength of mahjong programs. *Proceedings of the 17th International Conference on Agents and Artificial Intelligence, 2*, 124–132. https://doi.org/10.5220/0013112500003890

Weng, R. C., & Lin, C.-J. (2011). A Bayesian approximation method for online ranking. *Journal of Machine Learning Research, 12*, 267–300. https://jmlr.org/papers/v12/weng11a.html

White, H. (1982). Maximum likelihood estimation of misspecified models. *Econometrica, 50*(1), 1–25. https://doi.org/10.2307/1912526

White, M., & Bowling, M. (2009). Learning a value analysis tool for agent evaluation. *Proceedings of the 21st International Joint Conference on Artificial Intelligence*, 1976–1980. https://www.ijcai.org/Proceedings/09/Papers/326.pdf

---

## Appendix A. Proofs and details of the calculation

The earlier paper proves that, for every event decided by chance and given all information before it, the amount removed is zero on average (Lemmas 1 and 2 and Theorem 1 of that paper), and that this still holds when all hanchan of an account are added up and ranks are scored with fixed values (Theorem 6 of that paper). The rating of the arena does not belong to this case: the score of Section 4.2 changes with the strength parameters of the four players, and the strength parameters are in turn obtained from the scores. Whether the strength measured is still the original one when the removal of luck is put into such a model, and how the errors should be computed, therefore have to be proved separately (A.1 and A.2). The effects of replaced weights and of uneven seats are also problems that the earlier paper did not treat (A.3 and A.4). What the earlier paper has already proved is not repeated here.

### A.1 Conditions under which removing luck does not change the strength measured

**Proposition 1.** Let $`D_g`$ denote what is already settled before hanchan $`g`$ begins, including the four accounts, their seats and the versions they belong to. Suppose that whether the luck of an event is removed is already decided before the event happens. Then for every set of strength parameters $`v`$,

```math
E\left[ \hat S_{g,s}(v) \mid D_g \right] = E\left[ S_{g,s}(v) \mid D_g \right] .
```

*Proof.* $`L_{g,s,r}`$ is the sum of the $`L_t`$ of this hanchan. The network $`f`$ was trained on earlier hanchan and is fixed before this hanchan begins. By Theorem 1 of the earlier paper, the mean of every $`L_t`$ is zero given all information before the event; given $`D_g`$, the mean of their sum $`L_{g,s,r}`$ is therefore zero as well. The coefficient $`a_{g,s,r}(v)`$ is determined by $`v`$ and $`D_g`$ alone and has nothing to do with the outcome of this hanchan, so it can be treated as a constant when the mean is taken. Hence

```math
E\left[ \sum_{r=1}^{4} L_{g,s,r}\, a_{g,s,r}(v) \mid D_g \right] = \sum_{r=1}^{4} a_{g,s,r}(v)\, E\left[ L_{g,s,r} \mid D_g \right] = 0 .
```

Subtracting this term from $`S_{g,s}(v)`$ leaves the mean unchanged. ∎

**Corollary.** When the scores of every account are added up over all hanchan, the mean is the same with and without the removal of luck for every $`v`$. “The mean of the sum of the scores equals zero” is therefore the same set of equations, with the same solution. When only the strengths of the accounts are estimated, the solution of these equations is unique up to a common constant, provided that the accounts are all connected through shared tables and every order of finish is possible (Hunter, 2004); when the effect of seats is estimated at the same time, it is also required that the effect of seats can be distinguished from the strengths of the accounts.

As the number of hanchan increases, the strengths found with and without the removal of luck both approach this solution. This uses the usual conditions of the theory of estimating equations: the number of parameters is fixed, the information about every parameter increases with the number of hanchan, the solution of the equations is unique, and the sample mean of the scores converges uniformly to the population mean. The proof does not depend on whether the Plackett–Luce model is correct; when the model does not fit exactly, this solution is the set of strengths that maximises the expected log likelihood, that is, the one in the model that is closest to reality (White, 1982).

If the coefficient $`a_{g,s,r}(v)`$ is replaced by other values that are still determined by $`D_g`$ and $`v`$, the mean does not change, but the variance may decrease or increase (Appendix A.5). This paper uses the average score computed under the model because, when only the rank of this player is known, it is the best estimate of the score under this model (with the smallest mean squared error).

**Scope.** Proposition 1 requires that whether luck is removed does not depend on the outcome of the hanchan, and that the versions are given in advance. The calculation in this paper departs from this in two places. Luck is not removed from hanchan with a disconnection or penalty, and disconnections and penalties are known only when the hanchan is over; the versions were determined from the records of the whole period. Proposition 1 therefore cannot directly guarantee that the whole calculation is free of bias. Hanchan of the former kind make up 1.6%; when they are left out and the calculation is repeated, at least 9 of the original first ten accounts remain in the first ten (Section 5.6). For the latter, see Section 6.3.

### A.2 Calculation of the errors

**Proposition 2.** Under the conditions of Proposition 1, the mean slope of the equations does not change either when luck is removed.

*Proof.* The derivative of the amount removed with respect to $`v`$ is $`\sum_r L_{g,s,r}\, \partial a_{g,s,r}(v) / \partial v`$. A hanchan has only finitely many possible outcomes, so the derivative and the mean can be taken in either order. As in Proposition 1, the mean of $`L_{g,s,r}`$ is zero, and the rest is determined by $`D_g`$ and $`v`$ and is a constant, so the mean of this term is zero. ∎

The slope of the arena's formula can therefore still be used when the errors are computed. Write the scores of the four players of a hanchan, after luck is removed, as a column $`\hat s_g`$, and let $`X_g`$ be a matrix with four rows that marks the version and the seat of each player. The contribution of this hanchan to the whole set of equations is $`U_g = X_g^{\top} \hat s_g`$. Let $`H`$ be the negative of the derivative of the sum of the scores of the arena's formula with respect to the parameters, plus the constraint added when the equations are solved (the identity matrix). When different hanchan are treated as unrelated, the covariance matrix of the parameters is approximately

```math
\widehat V = H^{-1} \left( \sum_g U_g U_g^{\top} \right) H^{-\top} .
```

The scores of the four players of a hanchan are related to each other, so the sum has to be taken with whole hanchan as units. Finally, the average strength is set to zero, and the versions are combined into accounts, weighted by hanchan. If the matrix $`A`$ stands for these two steps, the covariance matrix of the strengths of the accounts is $`A \widehat V A^{\top}`$, which keeps the dependence between the versions of an account.

The arena chooses who meets whom according to earlier results. This does not affect Proposition 1, but the scores of different hanchan are not necessarily unrelated. Neither this dependence nor the uncertainty in inferring the versions is included in the errors above.

### A.3 Effect of an opponent's replaced weights on the ratings of other accounts

Define the **rating error** of an account as the strength used in the calculation minus its true strength at the time. Only the bias caused in this way is considered here, not the random error that comes from a limited number of hanchan, and the ranks at every table are assumed to follow the Plackett–Luce model.

**Proposition 3.** Suppose that the schedule is given, that an account has a strength parameter of its own for the period considered, that the players do not differ much in strength, and that the constraint added when the equations are solved is left aside. The average rating error of this account over the period is then approximately equal to the average rating error of all the opponents it meets in it.

*Proof.* Let $`\delta_s`$ be the true strength of player $`s`$ minus the strength used in the calculation, and $`\bar\delta`$ the average over the four players of the table. When the four players are equally strong, at the choice in which $`m`$ players are left, player $`s`$ is still among them with probability $`m/4`$, and the information it provides is $`(m/4)(1/m)(1-1/m)`$. For the three choices this is 3/16, 1/6 and 1/8, which add up to 23/48; by symmetry, the entry between player $`s`$ and another player is $`-23/144`$. When the strengths are close, the mean score of player $`s`$ is therefore approximately $`\frac{23}{36}(\delta_s - \bar\delta)`$. Because the account has a strength parameter of its own for this period, the equations make its scores add up to zero, and the average of $`\delta_s - \bar\delta`$ is zero; in other words, the average of its $`\delta_s`$ equals the average $`\delta`$ of the opponents it meets. Changing the sign on both sides gives the proposition. ∎

For example, suppose that the strength of an account in the first half of the month is estimated separately. One opponent appears in three tenths of its hanchan and makes up one tenth of all its opponents; the true strength of this opponent at the time is 60 points below the whole-month average strength that the arena gives it, and the other opponents have no error. The rating of this account in the first half of the month is then about 6 points too high. As long as the mix of opponents and this error stay the same, the bias does not disappear however many hanchan are played.

### A.4 Bias caused by unevenly assigned seats

The earlier paper also treated the starting seat as an event decided by chance, on the premise that every account takes each of the four seats with a probability of one quarter. Suppose that, according to the network, seat $`s`$ raises the score by $`c_s`$, and that the four $`c_s`$ add up to zero. If the share of hanchan in which an account takes seat $`s`$ is $`q_s`$, the mean of the amount removed is $`\sum_s q_s c_s`$, which is certain to be zero only if all $`q_s`$ equal one quarter. Converted with the amount of information found in the proof of Proposition 3, when the four players are close in strength, the rating of this account changes by about $`-471.4 \times \frac{48}{23} \sum_s q_s c_s`$ points.

This counts only the direct effect; the ratings of the other accounts change as well. To obtain an exact figure, the arena's formula can be computed twice, once with the effect of the starting seat removed as luck as before and once without, and the two ratings subtracted. The result is that the account with the highest share of hanchan as first dealer (75.3%) is rated 27.2 points higher when this effect is removed; for the 235 accounts with at least 2,000 hanchan, the absolute difference between the two ratings has a median of 1.6 points, and it exceeds 5 points for 21 of them. This paper does not remove this term. Instead, one parameter is added to the model for each of the four seats: the strength of account $`i`$ in seat $`s`$ is written as $`v_i + \tau_s`$, and these parameters are solved for together with the strengths of the accounts.

### A.5 Verification of the conclusions above on a small example

We checked the conclusions of Appendix A.1–A.3 on a small example. It has three events decided by chance and two choices by the players, and the final ranks also have several possibilities, 5,760 outcomes in all. The probability of every outcome can be computed exactly, so the means are obtained by adding up all outcomes one by one, without sampling.

1. Computed with the program actually used in this paper, for 12 arbitrary sets of strength parameters, the mean scores with and without the removal of luck differ by no more than $`2 \times 10^{-15}`$, and the strengths found differ by no more than $`10^{-12}`$ points. Differences of this size come from the rounding of the computer.
2. When the network is exactly right, the variance of the score is on average 0.956 times the original; when the network is replaced by random values, the variance rises on average to 1.28 times the original, but the mean of the score still does not change.
3. When the probability of one of the chance events is deliberately entered wrongly, the mean of the score changes at once, by 0.28 for the player that changes most. This shows that, if the program contained such an error, this check would find it.
4. The approximation of Proposition 3 was also compared with the exact solution: the opponent appears in one, three or six tenths of the hanchan, and the strengths differ by 20 or 60 points; in the six cases the two differ by at most about 0.13 points. For the example of Appendix A.3, the exact value is 6.06 points.

### A.6 Settings for the distribution of strength

Section 4.5 assumes that the true strengths of the 235 accounts come from a mixture of six normal distributions, and that the strengths found follow a joint normal distribution around the true strengths, with the covariance matrix computed as in Appendix A.2. Let $`m`$ be the median and $`s`$ the standard deviation of the 235 strengths found. The prior for the shares of the six distributions is a Dirichlet distribution with all parameters equal to 1/6; the prior for the mean of each distribution is a normal distribution with mean $`m`$ and standard deviation $`1.5s`$; the prior for the variance of each distribution is an inverse gamma distribution with shape parameter 2. The six variances share one scale parameter, whose prior is a gamma distribution with shape parameter 1/2 and rate parameter $`1/[2(s/8)^2]`$. The Gibbs sampler runs two chains; each first runs 1,000 iterations that are not used and then keeps 5,000, which gives 10,000 sets in all. When the two chains are computed separately, the confidence about which of two accounts is the stronger differs by at most 3.6 percentage points for any pair on the board, and the rating of an account by at most 0.95 points.

The pairwise comparisons were also checked in another way: without the distribution above, the difference between the two ratings before the processing of Section 4.5 is divided by the standard error of this difference, and the confidence is computed with the normal distribution. Computed in this way, the confidence reaches 95% for 81.4% of the pairs, close to the 80.7% of Section 5.6; the two ways disagree about which account is the stronger for only 98 pairs, and for all of these the confidence in Section 5.6 is below 68%.

### A.7 Calculation under other scoring rules

The scores of Section 5.9 are computed as follows. Let $`P_r`$ be the score of rank $`r`$, $`z`$ the final points minus 25,000 and divided by 1,000, and $`m_r`$ the average of $`z`$ for rank $`r`$. The score for every 1,000 points is $`\kappa`$: it is 0 for the arena's formula and the rank points of Tenhou, 0.1 for Miai and 1 for Mahjong Soul (Mahjong Soul in fact uses whole numbers; no rounding is applied here). When a player finishes in rank $`R`$, its score after luck is removed is

```math
y = P_R + \kappa z - \sum_{r=1}^{4} L_r \left( P_r + \kappa m_r \right) ,
```

where $`L_r`$ is the $`L_{g,s,r}`$ of Section 4.2. For the row of the arena's formula, $`P_r`$ is the score among equally strong players. The linear model assumes that the $`y`$ of each player minus the average of the four players of the table equals the strength of this player minus the average strength of the four players, plus the effect of the seat; it is solved by least squares, and the errors are again computed with whole hanchan as units. At a table with three average opponents, the amount by which an account scores above average is three quarters of the amount by which its strength exceeds the average level. Because $`m_r`$ is computed from the same hanchan, Proposition 1 holds only approximately here.
