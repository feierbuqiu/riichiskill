# Measuring Skill from Game Records in Riichi Mahjong: Provably Unbiased Luck Correction, Account-Level Inference, and Blind Tests on Sealed Data from Two Online Platforms

**feierbuqiu**

*Independent Researcher*

---

## Abstract

In four-player riichi mahjong, the standard deviation of a single game's outcome is roughly fifty times that of true playing strength among regular participants in a top-tier room, so rankings from raw outcomes need thousands of games to stabilise. We present a provably unbiased luck correction for game records, with account-level inference of playing strength built on it. At each chance event (seat order, deal assignment, draws and dora indicators), we subtract the difference between a fixed value function evaluated at the realised outcome and its exact conditional expectation over the unseen tiles. We prove that the corrected score preserves the expectation of the raw score for every player strategy and every value function fixed in advance, and that cumulative corrections retain zero mean under result-dependent stopping. Opponents' decisions are left uncorrected.

The method is validated on 2.32 million Tenhou and 3.07 million Mahjong Soul games and in blind tests on a further 1.23 million games kept sealed until plans and code were frozen (an internal registration). On sealed data, single-game score variance fell to 0.50–0.52 of its raw value on Tenhou and in Mahjong Soul's Throne Room, and to 0.62 in its Jade Room on the truncated score its incomplete logs allow (0.59 on a reconstructed final score, after unsealing). The removed luck component could not be predicted by any pre-game predictor tested, and prediction intervals for future account averages met their pre-registered coverage bands. For a fixed group of players, the correction divides the games required for any target precision by 2.00 on Tenhou, by 1.93 in the Throne Room and by 1.67–1.85 in the Jade Room. However, one year ahead, pairs predicted with at least 70% confidence were ordered correctly 4 to 7 percentage points less often than predicted on Tenhou and 10.5 to 12.4 less often in the Throne Room (corrected and raw outcomes); pre-registered superiority over dan, rating and stable dan reached significance in 2 of 6 comparisons; and a decision-level skill score did not outperform the luck-corrected record in the sole clean blind test.

**Keywords:** riichi mahjong; skill measurement; variance reduction; control variates; martingales; optional stopping; empirical Bayes; blind testing; game AI evaluation

---

## 1 Introduction

### 1.1 The measurement problem

Riichi mahjong is a four-player game of imperfect information played online by millions of participants. Online platforms rank accounts primarily by realised outcomes: Tenhou uses dan rank, promotion points and a rating, whereas Mahjong Soul uses rank points. These metrics summarise what an account has achieved in past play; they provide only a noisy proxy for underlying playing strength, and the discrepancy between the two is substantial.

Three factors account for this discrepancy. The first is random variation. A single game's finishing rank has a standard deviation of 1.118 rank units (assuming positions 1 to 4 are equally likely), whereas the standard deviation of true average rank among accounts with long records in Tenhou's Phoenix room is approximately 0.02 to 0.03 rank units (Section 7.8). The noise of a single game is therefore roughly fifty times the spread of true strength in standard deviations (about 2,500 times in variance), and outcome-based comparisons between regular players reach 95% average confidence only after tens of thousands of games per player (Section 7.8). The second factor is path dependence. Players tend to be promoted following favourable runs and demoted following unfavourable ones, and many stop playing after reaching a rank milestone or experiencing a losing streak. Stopping at a result-dependent time introduces bias into sample averages, while restricting attention to long-running accounts creates a selected sample (Heckman, 1979). The third factor is the lack of an objective benchmark for individual decisions. Scoring a player by agreement with a strong artificial intelligence (AI) agent or human experts measures conformity to that reference. Although AI-derived error rates distinguish rooms of differing overall calibre, the one published study known to us that examines players within Tenhou's Phoenix room found that such error rates did not track players' average rank (Ogami, 2025).

### 1.2 Measurement requirements

We formulate skill evaluation as a statistical measurement problem governed by six requirements established prior to examining the data.

| Requirement | Specification |
|---|---|
| R1 Defined estimand | The target quantity is specified in advance: an account's expected score per game under a stated scoring rule, within a stated room and period. |
| R2 Strategy-invariant unbiasedness | The correction must favour no particular playing style, and its unbiasedness must hold irrespective of model accuracy. |
| R3 Isolation of chance | Variation induced by opponents' decisions is intrinsic to competition and remains in the score. |
| R4 Validity under stopping and selection | Inference must remain valid when record length depends on realised outcomes. |
| R5 Honest uncertainty | Every estimate carries an uncertainty interval whose coverage is tested on future games. |
| R6 Falsifiability and reproducibility | Every claim is paired with an empirical check capable of refuting it, including blind tests on data kept sealed until the method is frozen. |

### 1.3 Approach and contributions

The framework comprises two layers (Figure 1). The **measurement layer** removes game-level chance via a control variate evaluated at chance nodes; it is unbiased by construction (Theorem 1) and serves as the primary output. The **prediction layer** incorporates a skill score computed from an account's discard and riichi decisions, calibrated against the measurement layer without an equivalent finite-sample unbiasedness guarantee. The main contributions of this study are as follows:

1. **A provably unbiased chance-node estimator covering all six types of chance event in riichi mahjong** (Section 4). Seat order, deal assignment, dora and kan-dora indicators, every live-wall and replacement draw, and ura-dora indicators are corrected using exact conditional distributions derived from the exchangeability of unseen tiles (Lemmas 1 and 2). We establish unbiasedness for arbitrary strategy profiles and pre-specified value functions (Theorem 1), an exact variance identity quantifying both the maximum attainable reduction and the penalty of approximation error (Theorems 2 and 3), structural zero-sum constraints (Theorem 4), the appropriate training objective (Theorem 5), timeline and predictable-inclusion rules enabling unbiased application to incomplete logs (Propositions 1 and 2), and martingale identities under result-dependent stopping (Theorem 6).
2. **A falsifiable validation protocol** (Section 6). Validation combines exhaustive enumeration of a toy game, seven deliberately planted errors with two controls, full replay and scoring verification, seed-based wall reconstruction, uniformity calibration across 1.19 billion Tenhou chance events, out-of-sample pre-game unpredictability tests, synthetic accounts and a simulated league with known ground truth, and blind tests across two platforms using plans, parameters and code frozen and hashed prior to unsealing.
3. **Large-scale cross-platform replication**: 2.32 million development and 0.19 million sealed Tenhou games, alongside 3.07 million development and 1.04 million sealed Mahjong Soul games, spanning three rooms with distinct scoring rules, including a room whose logs omit final-hand score changes, kan-dora indicators and ura-dora indicators. For these old-format logs, final scores are reconstructed from recorded actions via exact enumeration of the unrecorded indicators (Section 4.12); validated on 800,000 complete-log games, the reconstructed score correlates 0.997 with the true final score.
4. **Account-level inference with closed-form sample-size relations** (Section 5). We combine a normal–normal posterior using a record-length-specific population prior with a closed-form expression for average pairwise confidence (Proposition 3), showing that for a fixed group of players luck correction divides the required number of games by exactly the ratio of raw to corrected within-account variance (Corollary 1).
5. **Full reporting against pre-specified criteria** (Section 7), including checks that failed as well as the errors found after unsealing by a cross-review with an AI tool that had written none of the code, and their effects (Sections 6.4 and 8.4).
6. **Empirical findings on play and platform data**: the apparent rise in fourth-place rates after promotion is a stopping artefact, whereas an account's fourth-place rate is lower at 9-dan than at 7-dan; rankings under different scoring rules reverse on 5% of confident pairs; final hands are selected for high-scoring outcomes, so that their winners hold 28% more kan-dora and ura-dora han than is expected when this selection is ignored, and players measurably adjust their play in response to revealed kan-dora indicators (Section 4.12); and the blind test detected a seat-linkage breakdown in the Jade Room archive (Section 7.11).
7. **Accessible computation**: the entire pipeline, from raw log parsing to blind evaluation, runs on a single consumer desktop equipped with one 8 GB GPU, backed by automated tests and frozen hash manifests (Section 8.3).

### 1.4 Scope and interpretation

Because variance reduction depends on the accuracy of the chosen value function, reducing single-game variance by 50% does not imply that riichi mahjong is "50% luck". The estimand belongs to an account in a stated room and period, not to a person, and it represents the account's average level over its record, which diverges from current strength when skill evolves over time (Section 7.12). Finally, the decision-level score is a population-calibrated predictor; for accounts whose playing style lies outside the training data it may incur bias, and wherever it conflicts with the luck-corrected record, the luck-corrected record takes precedence.

```mermaid
flowchart LR
    A["Game records<br/>(event streams, XML)"] --> B["Replay engine<br/>state, unseen tiles,<br/>chance nodes"]
    B --> C["Value functions<br/>rank predictor G,<br/>draw / indicator / deal networks,<br/>exact ura enumeration"]
    C --> D["Per-game correction<br/>L = Σ β·[f(h,x) − E f(h,X)]"]
    D --> E["Corrected score<br/>Y − L"]
    E --> F["Account level<br/>posterior, intervals,<br/>pairwise confidence"]
    B --> G["Decision layer<br/>advantage of each decision<br/>(prediction, calibrated on Y − L)"]
    G --> F
    F --> H["Four-part report<br/>record · + decisions ·<br/>next level · change"]
    V1["Exact toy game,<br/>planted errors"] -.-> D
    V2["Uniformity, wall<br/>reconstruction,<br/>replay checks"] -.-> B
    V3["Pre-game unpredictability,<br/>synthetic accounts"] -.-> E
    V4["Sealed blind tests<br/>(frozen hashes)"] -.-> F
```

*Figure 1. System overview. Solid arrows indicate data flow; dotted arrows indicate the validation checks targeting each component.*

---

## 2 Background and related work

### 2.1 Chance in riichi mahjong

A standard game (hanchan) comprises a sequence of hands (kyoku), typically eight to twelve. Each hand begins with a freshly shuffled wall of 136 tiles consisting of 34 tile types with four copies each, where one copy of the five in each of the three numbered suits is a red five. Each player is dealt 13 tiles and the dealer takes the first draw. Fourteen tiles are set aside as the dead wall: dora indicators are revealed from it (one initially and one additional indicator after each kan), replacement draws following a kan are taken from it, and a player who wins after declaring riichi reveals the corresponding ura-dora indicators beneath the exposed dora indicators. Hand wins transfer points according to hand value; upon completion of the game, the four players are ranked by final points and the platform maps placements and point totals into rank points.

From a player's perspective, random outcomes enter through six event types: the seat order, dealt hands, revealed dora and kan-dora indicators, live-wall draws, replacement draws and ura-dora indicators. Every other event is either a decision made by one of the four players or a consequence fixed by the rules once the decisions and chance outcomes are given (payments, exhaustive draws and the end of the game).

### 2.2 Ranking systems on the two platforms

Tenhou's Phoenix room (four-player East–South games) awards $`+90`$, $`+45`$ and $`0`$ points for first, second and third place, and deducts $`15(d + 2)`$ points for fourth place at dan $`d`$, corresponding to $`-135`$ points at 7-dan and $`-180`$ at 10-dan (C-EGG, n.d.). Players are promoted upon reaching a cumulative point threshold and demoted if their points fall below zero. The "stable dan" is the dan level at which a player's empirical placement distribution $`(p_1, p_2, p_3, p_4)`$ yields zero expected points, namely $`(6p_1 + 3p_2)/p_4 - 2`$. Tenhou also tracks a rating $`R`$ updated after each game.

Mahjong Soul computes rank points as the final score difference from 25,000 in thousands (rounded up to the nearest integer), plus a placement bonus ($`+15`$, $`+5`$, $`-5`$, $`-15`$) and a room bonus. In the Jade Room (Master and Saint ranks), the room bonus is $`+110`$, $`+55`$ and $`0`$ for first to third place, with fourth-place penalties of $`-165`$, $`-180`$ or $`-195`$ at Master 1–3; in the Throne Room (Saint rank and above), the bonus is $`+120`$, $`+60`$ and $`0`$, with fourth-place penalties of $`-210`$, $`-225`$ or $`-240`$ at Saint 1–3 ("Quèhún májiàng," n.d.). Because Mahjong Soul logs omit individual player ranks, every account is evaluated under a fixed reference rank: Saint 2 in the Throne Room (rank weights $`+135`$, $`+65`$, $`-5`$, $`-240`$ plus the score term) and Master 2 in the Jade Room ($`+125`$, $`+60`$, $`-5`$, $`-195`$ plus the score term). On Tenhou we report average rank alongside net points under the 7-dan and 10-dan rules. All scoring rules are tabulated in Appendix B.

### 2.3 Rating systems

Rating systems such as Elo (1978), Glicko (Glickman, 1999) and TrueSkill (Herbrich et al., 2007) infer latent strength from game outcomes. They model luck as noise in the outcome and do not remove it; their aim is accurate matchmaking and prediction, and their precision is bounded by the information contained in final placements and scores. Moreover, these models treat the sequence of observed games as exogenous, leaving result-dependent stopping and account selection unaddressed.

### 2.4 Value-based variance reduction in game evaluation

Control variates are a well-established variance-reduction technique in Monte Carlo simulation (Glasserman, 2003; Lavenberg & Welch, 1981), and Henderson and Glynn (2002) demonstrated that martingales constructed from approximate value functions serve as effective control variates for Markov processes. Within game evaluation, DIVAT evaluated poker decisions against a hindsight baseline (Billings & Kan, 2006), and Zinkevich et al. (2006) characterised the general class of unbiased performance estimators constructed from value differences across chance and decision nodes. MIVAT learned the value function from historical play and restricted corrections to chance nodes (White & Bowling, 2009), whereas the Baseline method employed self-play of an existing agent as a control variate (Davidson et al., 2013). AIVAT extended variance reduction to decision nodes of players with known policies, enabling statistically meaningful evaluations of DeepStack and Pluribus against human professionals (Brown & Sandholm, 2019; Burch et al., 2018; Moravčík et al., 2017). Because human opponents' strategies are unknown, evaluating human records without bias restricts corrections to chance nodes (the MIVAT component); Section 4.9 demonstrates on a toy game how correcting opponents' decisions under an assumed strategy introduces bias.

### 2.5 Mahjong

Mahjong AI research has yielded strong agents on Tenhou (Kurita & Hoki, 2021; Li et al., 2020; Mizukami & Tsuruoka, 2015). Suphx introduced a global reward predictor mapping hand-end score states to expected final game rewards and evaluated agents offline across shared generated walls (Li et al., 2020); our rank predictor $`G`$ fulfils an analogous function. Quantitative empirical analysis of online game logs also has a long history in the mahjong community (Totsugeki Tōhoku, 2004, 2021).

The closest precursor to the present study is MJ-DLVAT (Ogami et al., 2024), built upon an earlier workshop paper (Ogami et al., 2023) and expanded in a master's thesis (Ogami, 2025). MJ-DLVAT adapts the MIVAT framework to Tenhou Phoenix-room logs using a residual convolutional network to value candidate draws, deal resampling to correct starting hands, and a reward predictor for ura-dora. For average rank, it reported a 45.5% variance reduction (39.9% from draws, 3.1% from deals and 2.0% from ura-dora), compared with 14% in the draw-only workshop version. Unbiasedness was assessed via an equivalence test with a 0.06 rank-unit tolerance across 49 players with more than 6,000 games each, who are survivors of the room. MJ-DLVAT addresses average rank alone, does not describe the seat order, kan-dora or replacement draws, omits account-level inference and stopping behaviour, and evaluates on held-out players drawn from the same time period without pre-frozen code or analysis plans.

Duplicate mahjong formats remove luck by design, either by replaying identical walls across all seat permutations (Lu & Li, 2024; Lu et al., 2023) or by assigning each seat a dedicated sub-wall (Tang et al., 2025). Such designs require experimental control prior to play and cannot be applied retrospectively to archival games; furthermore, Tang et al. (2025) show that tile calls shift subsequent draw assignments in most draws, so even shared walls do not fully equalise chance.

Table 1 compares these approaches.

*Table 1. Comparison of skill-measurement approaches.*

| | Rating systems | AI agreement / error rate | Duplicate formats | MIVAT / AIVAT | MJ-DLVAT | This work |
|---|---|---|---|---|---|---|
| Applicable to archival human games | Yes | Yes | No | Yes (MIVAT part) | Yes | Yes |
| Removes chance variation | No | Indirectly | By design | Yes | Yes | Yes |
| Strategy-invariant unbiasedness, independent of model accuracy | — | No | Yes | Yes | Yes (by construction) | Yes (proved, Theorem 1) |
| Chance events of riichi mahjong covered | — | — | — | — | Draw, deal, ura | All six event types |
| Multi-component estimands (rank distribution, rank points) | — | — | — | General | Average rank | Rank distribution; scoring rules of three rooms |
| Result-dependent stopping and selection | No | No | Not applicable | No | No | Partial: sum identities (Theorem 6) and anytime-valid sequences; posterior checked on future games (Section 5.5) |
| Pre-game unpredictability tested | — | — | — | — | No | Yes |
| Blind evaluation on future sealed data with frozen plans | — | — | — | — | No (held-out players, same period) | Yes, two platforms (internal registration) |

### 2.6 Statistical background

Shrinking noisy account averages towards a population mean follows the empirical Bayes framework (Efron & Morris, 1975; Morris, 1983). The ratio of true-score variance to observed variance corresponds to reliability in classical test theory (Lord & Novick, 1968), whose scaling with sample length follows the Spearman–Brown formula (Brown, 1910; Spearman, 1910). Under the likelihood principle, a data-dependent stopping rule leaves a Bayesian posterior unchanged given a fixed prior (Berger & Wolpert, 1988), whereas conventional fixed-sample frequentist intervals lose nominal coverage when evaluated at a data-dependent stopping time. Confidence sequences maintain simultaneous validity across arbitrary stopping times, both asymptotically in Gaussian-mixture form (Waudby-Smith et al., 2024) and in finite samples for bounded observations (Waudby-Smith & Ramdas, 2024). To prevent in-sample overfitting when models are applied to evaluation data, we use cross-fitting (Chernozhukov et al., 2018), addressing leakage concerns highlighted in machine-learning-based empirical work (Kapoor & Narayanan, 2023). Finally, freezing analysis specifications before observing test outcomes follows the principles of pre-registration (Nosek et al., 2018).

---

## 3 Data

### 3.1 Sources

All analysed records come from publicly accessible historical archives of the two platforms; no game records are redistributed. For Tenhou we processed original XML logs (recording player names, dan, rating, shuffle seed and scoring details) alongside mjai JSON event streams; for Mahjong Soul we used mjai event streams exclusively. Every source file was verified against SHA-256 digests prior to processing, and no game server or statistics site was contacted at any stage. Table 2 summarises the corpus.

*Table 2. Summary of datasets. Development datasets were used to build, tune and diagnose the methodology; sealed datasets were opened once after methods, parameters and evaluation scripts had been frozen.*

| Platform, room | Development period | Development games | Sealed period | Sealed games | Accounts (development) |
|---|---|---:|---|---:|---:|
| Tenhou, Phoenix room, four-player East–South | 2009–2024 | 2,321,348 (rule type 169) | 2025 and January 2026 | 178,897 (2025) and 12,188 (2026) event streams; 139,876 games of 1 Jan – 16 Oct 2025 with complete XML records | 12,688 |
| Mahjong Soul, Throne Room, four-player South | 2019–2024 | 760,061 | 1 Jan – 3 Feb 2026 | 23,182 | 28,656 |
| Mahjong Soul, Jade Room, four-player South | 2019 – 19 Aug 2024 (usable for account-level analysis) | 1,960,469 of 2,310,163 | 2025 and Jan–Feb 2026 | 934,144 and 86,222 | 167,201 (to 19 Aug 2024; 183,513 across the full development period) |

Two structural features of the Jade Room archive require dedicated treatment. First, 98.2% of Jade Room records (2,268,566 of 2,310,163 games, representing 74% of all Mahjong Soul games) are stored in an older format that logs every draw, discard, call, riichi declaration and win, yet omits the score changes of each hand, kan-dora indicators and ura-dora indicators. Score transfers for all non-final hands can be recovered exactly from the starting scores of the subsequent hand. For the final hand, score changes are recomputed from the recorded actions (Section 4.12): wins are scored from the replayed hand state, exhaustive draws from players' tenpai status, and the unrecorded kan-dora and ura-dora indicators are averaged over their conditional distribution given the log under the model of Section 4.12: an exact enumeration over the unseen tiles, restricted to outcomes under which the game concluded on that hand, with a fitted adjustment (three parameters per room) for players' response to revealed kan-dora. Tested on 800,000 complete-log games with known final scores, recomputation using recorded indicators matches the last hand's score transfer in 99.99% of games, while reconstruction from old-format information alone yields an error standard deviation of 12.2 rank points per seat in the Throne Room and 10.8 in the Jade Room, achieving a 0.997 correlation with the true final score. By comparison, the rank and points at the start of the final hand (which served as the pre-registered blind-test outcome for these logs; Section 6.4) correlate 0.87 with the true final score.

Second, the Jade archive represents an approximately 13% sample of room activity (plausible range 0.115 to 0.165), with no sign that games were collected around particular accounts (Section 7.12; how the sample was drawn is not documented), and with a median of 21 sampled games per account.

In Mahjong Soul event streams recorded up to 23 May 2023, as well as in all old-format games, the log converter represents the dealer's 14th starting tile as a first draw by selecting the highest tile in sorted order. Because this tile is deterministically selected rather than drawn at random, it is excluded from chance nodes, and unseen-tile counts for the initial dora indicator are adjusted accordingly (Section 7.2). The converter behaviour changed during 24 May 2023; we therefore exclude the 552 Throne Room games played on that date and assign every other game's converter regime strictly from its date, which is known prior to play. An earlier version of the pipeline inferred the regime from tile patterns across all hands of a game, inadvertently allowing later hands to influence earlier corrections (Sections 6.4 and 8.4). Because usable 2025 Throne Room logs were unavailable, the Throne Room sealed period spans 1 January to 3 February 2026.

### 3.2 Accounts

On Tenhou, each account corresponds to a player name mapped to a secret random identifier prior to analysis. On Mahjong Soul, logs record nicknames only; accounts are indexed by nickname and renamed accounts cannot be linked. Game counts per account are heavily right-skewed: on Tenhou the median account has 268 games and 2,568 accounts have at least 1,000 games, whereas in the Throne Room the median is 14 games and 555 accounts reach 1,000 games.

### 3.3 Periods and sealing

Figure 2 illustrates the split between development periods and the sealed periods reserved for blind testing.

```mermaid
gantt
    title Development and sealed periods
    dateFormat YYYY-MM-DD
    axisFormat %Y
    section Tenhou Phoenix
    Value-function training (2009–2022)      :t1, 2009-01-01, 2022-12-31
    Development evaluation (2023–2024)       :t2, 2023-01-01, 2024-12-31
    Sealed (opened once)                    :crit, t3, 2025-01-01, 2026-01-31
    section Mahjong Soul Throne
    Development, two-fold cross-fitting     :m1, 2019-01-01, 2024-12-31
    Sealed (opened once)                    :crit, m2, 2026-01-01, 2026-02-03
    section Mahjong Soul Jade
    Development (linkage intact)            :j1, 2019-01-01, 2024-08-19
    Linkage defect (game level usable)      :j2, 2024-08-20, 2024-12-31
    Sealed (opened once)                    :crit, j3, 2025-01-01, 2026-02-05
```

*Figure 2. Development and sealed periods. Sealed games were counted but not parsed until methods, parameters and evaluation scripts had been frozen and hashed. The Jade Room seat-linkage defect (Section 7.11) was identified during the sealed evaluation.*

The sealed archive holds 1,234,633 games (191,085 Tenhou, 23,182 Throne Room and 1,020,366 Jade Room), and each test uses the part of it that its question allows. The main Tenhou variance test uses the 139,876 games of 1 January to 16 October 2025 with complete XML records; the Throne Room tests use 23,178 games, and their account-level comparisons the 417 accounts with at least 20 sealed games; the sealed Jade Room games support game-level tests only, because seat linkage fails after 19 August 2024 (Section 7.11).

### 3.4 Ethics and privacy

All outputs pertaining to individual accounts remain exclusively on the local analysis machine. Every table about real accounts in the project, and every such number in this paper, aggregates at least 20 accounts. In tables of account pairs the count given is that of the accounts from which pairs were sampled, and a cell holds the sampled pairs that meet its condition (128 pairs in the smallest cell of the published pairwise tables). The one exception is Example 1 (Section 7.4), which shows the corrections of a single game hand by hand, without its date, its identifier or its players. Nicknames and names never appear in any output; a single permission-restricted mapping file links internal identifiers to names and is not part of the analysis. No individual account's estimate or ranking is published.

---

## 4 Methodology I: unbiased luck correction

### 4.1 Setting and notation

A game unfolds as a finite sequence of steps terminating at a random step $`S`$ with $`E[S] < \infty`$. Randomness enters from three independent sources: (i) each hand's wall is a uniformly random permutation of the 136 tiles, independent across hands; (ii) the seat order is drawn uniformly from the 24 seat permutations; and (iii) players may randomise their actions using private randomness independent of the walls and seat order. At any decision point, a player's **information set** comprises their own concealed tiles, all public table state and all prior observations; the player's action distribution may be any function of this information set, with arbitrary strategies permitted.

Let $`H_t`$ denote the **full-information history** up to step $`t`$, containing everything observed by at least one player (all four hands, melds, discards, revealed indicators, actions, scores and seats). Every player's information set is a function of $`H_t`$. The set of **unseen tiles** $`U_t`$ consists of all tiles not yet observed by any player, comprising the live wall and the unrevealed portion of the dead wall. We write $`n_t(c)`$ for the number of unseen tiles of kind $`c`$ (37 kinds, distinguishing red fives from plain fives) and $`|U_t|`$ for their total count.

A **chance node** is a step at which one or more unseen tiles are revealed to at least one player (a live-wall draw, a replacement draw, a dora or kan-dora indicator, or the ura-dora indicators), together with the seat-order and deal nodes. We denote by $`Y`$ the score of one seat in one game under a fixed scoring rule: a linear function of the seat's rank vector $`r \in \{0,1\}^4`$, plus the rounded score term for Mahjong Soul.

### 4.2 Two lemmas on exchangeability

**Lemma 1 (next tile).** For every step $`t`$ and every full-information history $`h`$ with positive probability, conditional on $`H_t = h`$ the unseen tiles are arranged uniformly over the unrevealed positions. Consequently, the probability that the next revealed position contains a tile of kind $`c`$ is $`n_t(c)/\lvert U_t\rvert`$.

*Proof.* We proceed by induction over steps. At the outset of a hand, all wall permutations are equally likely. Assume the claim holds given $`H_t = h`$. If step $`t+1`$ reveals a tile position, the identity of that position is determined by the rules and by $`h`$; conditioning a uniform arrangement on the tile at one position preserves uniformity over the remaining unseen tiles and positions. If step $`t+1`$ is a player decision yielding action $`a`$, the distribution of $`a`$ depends solely on the player's information set (a function of $`h`$) and independent private randomness. Thus $`P(a \mid h, w) = P(a \mid h)`$ for every arrangement $`w`$ of the unseen tiles, and Bayes' theorem gives $`P(w \mid h, a) = P(a \mid h, w)\,P(w \mid h)/P(a \mid h) = P(w \mid h)`$. ∎

**Lemma 2 (deal assignment).** At the start of a hand, conditional on the preceding history, the unordered collection of four 13-tile hands and the arrangement of the remaining 84 tiles, each of the 24 assignments of the four hands to the four seats has probability $`1/24`$.

*Proof.* The dealt tiles occupy 52 fixed positions in the wall, mapped deterministically to the four seats by the rules. Swapping the position blocks of any two seats defines a permutation of the 136 wall positions that leaves the uniform wall distribution invariant and fixes the remaining 84 positions. All 24 assignments of the dealt hands to the seats therefore have equal probability. ∎

Lemma 1 relies on three conditions each of which is checked in Section 7: uniform wall shuffling (A1), independence of player actions from unseen tiles (A2, enforced by the game rules) and exact accounting of $`n_t(c)`$ (A3).

### 4.3 The estimator

Let $`f(h, x)`$ be any bounded function of a pre-node history $`h`$ and candidate outcome $`x`$, fixed prior to observing the game being corrected. At chance node $`t`$ with pre-node history $`H_{t-}`$, realised outcome $`X_t`$ and conditional distribution $`p_t(\cdot \mid H_{t-})`$, define

```math
L_t \;=\; f(H_{t-}, X_t) \;-\; \sum_x p_t(x \mid H_{t-})\, f(H_{t-}, x).
```

The conditional laws $`p_t`$ are exact (Table 3). The luck-corrected score is

```math
\hat Y \;=\; Y - L, \qquad L = \sum_{t} \beta_{k(t)}\, L_t ,
```

where $`k(t)`$ indexes the category of node $`t`$ and the coefficients $`\beta_k`$ are fixed in advance ($`\beta_k = 1`$ throughout; the pre-registered blind test for old-format Jade logs used coefficients estimated on independent data, as described in Section 4.11).

*Table 3. Chance node categories and their exact conditional distributions.*

| Category | Timing | Candidate outcomes | Conditional law | Correction |
|---|---|---|---|---|
| Seat order | Start of game | 4 seats | $`1/4`$ each | Value at realised starting seat minus average across all four seats |
| Deal | Start of each hand | 24 assignments of the four dealt hands to seats | $`1/24`$ each (Lemma 2); in Mahjong Soul logs with converter-selected dealer draws, the weights of Section 4.11 | Value at realised assignment minus weighted average across all 24 assignments |
| Dora indicator | Following the deal | 37 tile kinds | $`n_t(c)/\lvert U_t\rvert`$ (Lemma 1) | Value at realised indicator minus probability-weighted average |
| Draw, replacement draw | Every draw | 37 tile kinds | $`n_t(c)/\lvert U_t\rvert`$ | Value at realised draw minus probability-weighted average |
| Kan-dora indicator | Following a kan (Proposition 1) | 37 tile kinds | $`n_t(c)/\lvert U_t\rvert`$ | Value at realised indicator minus probability-weighted average |
| Ura-dora indicators | Win after riichi | Ordered draws without replacement, one per exposed dora indicator | Exact enumeration | Change in predicted final ranks after recomputing hand value for each outcome |

One remark on the deal node. Its pre-node history contains the four dealt hands as an unordered collection, and its outcome is the assignment of those hands to the seats (Lemma 2). The correction therefore removes the luck of which seat receives which hand and leaves in the score the luck of which four hands were dealt, for example whether any of them is close to a win. That composition is not a node of Table 3. Throughout the paper, chance-node correction means correction at the nodes of Table 3, and the ceiling of Theorem 3 is the ceiling for those nodes.

### 4.4 Unbiasedness

**Theorem 1 (unbiasedness).** At every chance node, $`E[L_t \mid H_{t-}] = 0`$. Consequently, for every scoring function $`Y`$, every four-player strategy profile and every admissible choice of $`f`$ and $`\beta`$,

```math
E[\hat Y] = E[Y],
```

and the equality likewise holds conditionally on any information available prior to the start of the game (before the seat order is drawn; once seats are revealed, the seat-order correction is already determined).

*Proof.* By Lemmas 1 and 2, $`p_t`$ is the exact conditional distribution of $`X_t`$ given $`H_{t-}`$, so $`E[f(H_{t-}, X_t) \mid H_{t-}] = \sum_x p_t(x \mid H_{t-}) f(H_{t-}, x)`$ and hence $`E[L_t \mid H_{t-}] = 0`$. Indexing game steps by $`s = 1, 2, \dots`$, set $`D_s = \beta_{k(s)} L_s`$ if step $`s`$ occurs and is a chance node, and $`D_s = 0`$ otherwise. Because step existence, node type and category are all determined by the preceding history, $`\{D_s\}`$ forms a martingale difference sequence with respect to the full-information filtration, and $`M_n = \sum_{s \le n} D_s`$ is a martingale with increments bounded by $`2 \max_k |\beta_k| \sup |f|`$. Since $`S`$ is a stopping time with $`E[S] < \infty`$ and $`L = M_S`$, the optional stopping theorem for martingales with bounded increments (Williams, 1991, Section 10.10) yields $`E[L] = E[M_0] = 0`$. Any pre-game information is contained in every $`H_{t-}`$, so conditioning on it preserves the argument. ∎

Three properties clarify the scope of Theorem 1. First, $`f`$ may condition on all four players' hands via the full-information history $`H_{t-}`$, while strictly excluding unseen tiles; a more accurate $`f`$ reduces variance without affecting unbiasedness, whereas conditioning on unseen tiles introduces bias (Section 7.3). Second, Theorem 1 governs single-game expectations; multi-game averages under result-dependent stopping are addressed in Theorem 6. Third, unbiasedness alone does not guarantee variance reduction, which depends on the accuracy of $`f`$ as formalised in Theorem 3.

### 4.5 Node placement and predictable inclusion

**Proposition 1 (timeline rule).** A chance outcome may be placed on the estimator's timeline at or before the moment any player first observes it, never later; furthermore, it may not be placed before the outcome that determines whether the node exists.

*Proof sketch.* Placing an outcome earlier than its physical revelation augments the estimator's history with a tile unseen by any player. Because no player's information set expands, the decision step in Lemma 1 remains intact and the remaining unseen tiles stay uniformly distributed. Conversely, placing an outcome after its revelation invalidates the decision step: intervening player actions may depend on the revealed tile, violating $`P(a \mid h, w) = P(a \mid h)`$ and distorting its conditional distribution. For existence, after an open or added kan, the kan-dora indicator is revealed only if the replacement draw does not produce a win. Placing the kan-dora node ahead of the replacement draw would condition its existence on a non-winning replacement draw, leaking future information into the estimator. ∎

Accordingly, the implementation places closed-kan dora indicators at the kan itself, open- and added-kan dora indicators after the replacement draw, and ura-dora indicators at the win. In an earlier version that placed all kan-dora indicators at the kan, the resulting leakage was flagged by the replacement-draw zero-mean check (standardised residual SDs of 1.13–1.39 before the fix, dropping to 0.87–1.01 afterwards).

**Proposition 2 (predictable inclusion).** For any weight $`w_t \in [0,1]`$ measurable with respect to $`H_{t-}`$, the weighted sum $`\sum_t w_t \beta_{k(t)} L_t`$ has expectation zero. In contrast, a weight depending on $`X_t`$ or subsequent events generally incurs bias.

*Proof.* Because $`w_t`$ is $`H_{t-}`$-measurable, $`E[w_t L_t \mid H_{t-}] = w_t E[L_t \mid H_{t-}] = 0`$, preserving the martingale difference property. If $`w_t`$ depends on $`X_t`$, then $`E[w_t L_t \mid H_{t-}] = \mathrm{Cov}(w_t, L_t \mid H_{t-})`$, which is generally non-zero. ∎

Proposition 2 enables unbiased correction of old-format Jade logs. A naive exclusion rule such as omitting nodes from the final hand violates predictability because whether a hand is final depends on how it concludes. Instead, nodes are grouped predictably into hands preceding South 4 and hands from South 4 onwards, and all nodes following the first kan in a hand are excluded because the unrecorded kan-dora indicator is visible to players (Section 4.11).

### 4.6 Variance

**Theorem 2 (orthogonality).** For any two chance nodes $`s < t`$ within the same game, $`E[L_s L_t] = 0`$. Consequently,

```math
\mathrm{Var}(Y - L) \;=\; \mathrm{Var}(Y) - 2\sum_t \beta_{k(t)} E[Y L_t] + \sum_t \beta_{k(t)}^2 E[L_t^2].
```

*Proof.* Because $`L_s`$ is determined by $`H_{t-}`$, the tower property gives $`E[L_s L_t] = E[L_s\, E[L_t \mid H_{t-}]] = 0`$. All cross terms therefore vanish upon expanding $`\mathrm{Var}(Y - L)`$, and $`E[L] = 0`$ implies $`\mathrm{Cov}(Y, L_t) = E[Y L_t]`$. ∎

Theorem 2 implies that variance reductions across node categories are additive. Empirically, on the 2023–2024 Tenhou evaluation games, the five single-category reductions sum to 49.94 percentage points, closely matching the 49.91 percentage points achieved jointly (Section 7.4).

**Theorem 3 (variance identity).** Let $`L^*_t = E[Y \mid H_{t-}, X_t] - E[Y \mid H_{t-}]`$ denote the correction obtained using the exact conditional expectation as $`f`$. With unit coefficients ($`\beta_k = 1`$),

```math
\mathrm{Var}(Y - L) \;=\; \mathrm{Var}(Y) \;-\; \sum_t E[(L^*_t)^2] \;+\; \sum_t E[(L_t - L^*_t)^2].
```

*Proof.* Since $`L_t`$ is a function of $`(H_{t-}, X_t)`$ with zero conditional mean, $`E[Y L_t] = E[E[Y \mid H_{t-}, X_t]\, L_t] = E[(L^*_t + E[Y \mid H_{t-}])\, L_t] = E[L^*_t L_t]`$. Substituting into Theorem 2 gives $`-2E[L^*_t L_t] + E[L_t^2] = E[(L_t - L^*_t)^2] - E[(L^*_t)^2]`$. ∎

The first summation represents the maximum variance reduction achievable through correction at the chance nodes of Table 3, namely the component of score variance attributable to the outcomes of those nodes under the strategies actually played. The second summation captures the variance penalty of approximating $`E[Y \mid H_{t-}, X_t]`$ by $`f`$. With $`f \equiv 0`$ the two sums cancel each other, whereas a poorly specified $`f`$ can inflate variance; a variance reduction is therefore an empirical result to be measured on held-out games, not a theorem. Scaling each category by a pre-specified constant $`\beta_k`$ preserves Theorem 1, with the variance-minimising slope given by

```math
\beta_k^* \;=\; \frac{\sum_{t \in k} E[L^*_t L_t]}{\sum_{t \in k} E[L_t^2]} \;=\; \frac{\mathrm{Cov}(Y, L^{(k)})}{\mathrm{Var}(L^{(k)})},
```

the regression slope of the score on the category's cumulative correction $`L^{(k)}`$, which must be estimated on an independent sample.

### 4.7 Structural zero sums

**Theorem 4.** If $`f`$ outputs a probability distribution over the 24 possible finishing orders of the four seats, mapped to the $`4 \times 4`$ seat-by-rank matrix of marginal probabilities, then every node correction $`L_t`$ is a $`4 \times 4`$ matrix whose rows and columns each sum to zero.

*Proof.* Any probability distribution over the 24 permutations induces a doubly stochastic $`4 \times 4`$ matrix with unit row sums (each seat occupies one rank) and unit column sums (each rank is assigned to one seat). As the difference between one such matrix and a convex combination of them, $`L_t`$ necessarily has zero row and column sums. ∎

Accordingly, the four seats' corrected rank vectors still sum to the all-ones vector, and each seat's corrected rank vector still sums to one. Individual corrected entries may fall outside $`[0,1]`$; they act as linear summands to be averaged across games and must not be clipped, as clipping is non-linear and invalidates Theorem 1. Whereas MIVAT and MJ-DLVAT enforce only the across-seat zero-sum constraint by subtracting the player mean (Ogami et al., 2024; White & Bowling, 2009), parameterising $`f`$ over finishing orders enforces both constraints structurally.

### 4.8 Training objective

Let $`L_{\theta,t}`$ denote the correction generated by a value function with parameters $`\theta`$, and let $`b(H_{t-})`$ be a baseline depending exclusively on pre-node history.

**Theorem 5.** (i) If $`b`$ does not depend on $`\theta`$, then $`\sum_t E[(Y - b(H_{t-}) - L_{\theta,t})^2] = \mathrm{Var}(Y - \sum_t L_{\theta,t}) + \text{const}`$. (ii) If $`b`$ shares parameters with $`L_\theta`$, the two objectives need not share the same minimiser. (iii) Minimising $`E[(Y - q(H_{t-}, X_t))^2]`$ over all functions $`q`$ yields $`q^* = E[Y \mid H_{t-}, X_t]`$, whose induced correction is $`L^*_t`$.

*Proof.* (i) Expanding the left-hand side gives $`\sum_t E[(Y - b_t)^2] - 2\sum_t E[(Y - b_t) L_{\theta,t}] + \sum_t E[L_{\theta,t}^2]`$. Since $`b_t`$ is $`H_{t-}`$-measurable, $`E[b_t L_{\theta,t}] = 0`$, and Theorem 2 shows that the remaining terms equal $`\mathrm{Var}(Y - \sum_t L_{\theta,t})`$ up to an additive constant. (ii) Take $`X = \pm 1`$ with equal probability, $`Y = X`$, $`L_\theta = \theta X`$ and $`b_\theta = \theta`$: $`\mathrm{Var}(Y - L_\theta) = (1 - \theta)^2`$ is minimised at $`\theta = 1`$, whereas $`E[(Y - b_\theta - L_\theta)^2] = (1 - \theta)^2 + \theta^2`$ is minimised at $`\theta = 1/2`$. (iii) Follows directly from the $`L^2`$-projection property of conditional expectation. ∎

Guided by part (iii), we train each value function via supervised regression on the realised candidate alone, substituting the rank predictor's hand-end output for the noisier game-end outcome $`Y`$. The regression target is that output minus the rank predictor's output at the start of the same hand, a baseline of the kind allowed by part (i): it depends only on the history before the node, shares no parameters with the value function, and cancels in the correction. Any approximation error in $`G`$ affects variance reduction by shifting $`f`$ relative to $`q^*`$, without affecting the unbiasedness guarantee of Theorem 1. Variance-minimising coefficients $`\beta_k`$ may be estimated on held-out validation years; Section 4.11 details the exact coefficients deployed.

### 4.9 Exclusion of opponents' decisions

AIVAT achieves substantial additional variance reduction by also correcting decision nodes of players whose policies are known (Burch et al., 2018). For human opponents, true policies are unobserved. Applying a decision-node correction under an assumed opponent policy violates zero conditional expectation. In the toy game (Section 7.3), correcting opponents' decisions with a misspecified policy introduced a bias of 0.08 to 0.09 points while simultaneously achieving a *lower* variance ratio than the valid chance-only estimator (0.134 versus 0.170); correcting with the true policies, feasible only in simulation, remained unbiased. A lower variance is therefore not evidence of a better estimator, and every candidate variant in this study was required to pass zero-mean and pre-game unpredictability checks alongside variance evaluation.

### 4.10 Assumptions and their verification

Table 4 summarises the assumptions underlying Theorems 1–6, the consequence of violating each, and the corresponding empirical checks.

*Table 4. Assumptions underlying Theorems 1–6 and the checks applied to each.*

| | Assumption | Consequence of violation | Check (Section) |
|---|---|---|---|
| A1 | Walls are uniformly shuffled | Lemma 1 fails; bias | Uniformity calibration across chance nodes; seed-based reconstruction of Tenhou walls (7.1, 7.2) |
| A2 | Decisions are independent of unseen tiles | Lemma 1 fails; bias | Guaranteed by the rules of the game for honest play; systematic violations would distort calibration, though calibration does not serve as a cheating detector |
| A3 | Logs are complete and unseen-tile counts are exact | Misspecified $`p_t`$; bias | Event-level conservation of all 136 tiles; payment recomputation for all wins; uniformity calibration (7.1) |
| A4 | $`f`$ is independent of the game being corrected | Correction absorbs skill | Temporal separation of training and evaluation periods; cross-fitting audits; planted-leak test (7.3, 7.5) |
| A5 | No chance outcome is placed after player observation | Bias | Enforced in code; toy-game counterexample (7.3) |
| A6 | $`f`$ excludes unseen tiles | Bias | Truncation-invariance test verifying that states and node inputs from truncated logs match full replays (7.1) |
| A7 | Only chance nodes are corrected | Bias unless true opponent strategies are known | Structural design; toy-game demonstration (4.9) |

### 4.11 Instantiation

**Rank predictor $`G`$.** A multilayer perceptron (three hidden layers of width 256; 79 input features encoding round, repeat counter, riichi deposits, dealer seat, four scores, score differences, distances to the 30,000-point and zero-point thresholds, current ranks and remaining hands) outputs a probability distribution over the 24 finishing orders at the start of any hand. Three rolling versions were trained by cross-entropy loss (G1: 2009–2016; G2: 2009–2020; G3: 2009–2022, totalling 20.0 million hand starts). On subsequent years, G3 achieved a per-seat log loss of 1.112 compared with 1.386 for the uniform baseline, with expected calibration error below 0.005. $`G`$ evaluates terminal hand states in the ura-dora enumeration and supplies training targets for the node networks described below.

**Draw network.** At each draw node, a multilayer perceptron of width 1,024 with six layers (5.35 million parameters) receives an 80-dimensional representation of the pre-draw full-information state (round, scores, ranks, remaining live-wall tiles, turn number, kan count, riichi states, open melds, each player's shanten and effective-tile counts, dora counts, furiten status and discards) together with the features of a candidate tile: whether it reduces the drawer's shanten or completes the hand, whether it is dora, and whether it completes the hand of an opponent who is tenpai without riichi or with riichi. These features divide the tiles into 12 classes, and all tiles of a class receive the same output. For each class, the network outputs 16 entries (four relative seats by four ranks), projected onto zero row and column sums (the row and column means of the $`4 \times 4`$ array are subtracted and its overall mean is added back). Expectations over the 37 tile kinds are computed exactly from unseen-tile counts. The network was trained on 37.3 million pre-draw states sampled from 2009–2022 under mean squared error against the change in $`G`$'s rank distribution from the start to the end of the hand (Section 4.8). Training used the AdamW optimiser with batches of 8,192 states, a learning rate of $`10^{-3}`$ reached by linear warm-up and halved whenever the validation loss failed to improve for one epoch, and weight decay $`10^{-5}`$; it stopped after three epochs without improvement, and the parameters with the lowest validation loss were kept. The validation games are a fixed 5% of the games of the training years, selected by a hash of the game identifier and excluded from training; they serve early stopping, model selection and the coefficient fits reported below, and no game of the evaluation years (2023 onwards) enters either set.

**Indicator and deal networks.** The dora- and kan-dora-indicator network is a multilayer perceptron of the same form (width 512, four layers, 0.84 million parameters); its candidates are the 37 indicator kinds, each described by the number of dora every seat would gain. The deal network (5.45 million parameters) encodes each of the four dealt hands, combines the encodings under each of the 24 seat assignments with the state of the hand, and scores the assignments through a multilayer perceptron with residual connections (width 768, four blocks). Both use the regression target and validation games of the draw network. The indicator network was trained with the draw network's settings; the deal network with AdamW at a learning rate of $`3 \times 10^{-4}`$, weight decay 0.01, dropout 0.1 and an exponential moving average of the parameters (decay 0.999), stopping after five epochs without improvement.

**Ura-dora.** For every win following a riichi declaration, all admissible sets of ura-dora indicators are enumerated without replacement from the unseen tiles. Hand values are recomputed from the recorded han and fu with each candidate ura-dora count substituted, subsequent payments and next-hand starting states are updated, and $`G`$ evaluates each resulting state. The correction equals the realised evaluation minus its probability-weighted expectation.

**Tenhou deployment.** Networks trained on 2009–2022 are applied to 2023–2026 games with unit coefficients ($`\beta_k = 1`$) across all reported results. Variance-minimising coefficients fitted on the validation games of 2020–2022 (for average rank: seat order 0.258, deal 1.037, indicators 0.948, draws 0.968, ura-dora 0.996) reduced the development variance ratio negligibly, from 0.5012 to 0.5009, and were therefore left unused.

**Mahjong Soul, complete logs (Throne Room and new-format Jade).** The Tenhou networks were first evaluated directly and then fine-tuned on Mahjong Soul logs via two-fold cross-fitting: games were partitioned into two folds by hashing the game identifier, and each fold was corrected solely by networks fine-tuned on the opposite fold. The opposite fold contains games played after the game being corrected, and the course of those games can depend on its outcome through the later behaviour of its players. Assumption A4 then holds exactly only if those later games carry no trace of the corrected game's chance outcomes, and the cross-fitted development figures rest on that trace being negligible. The sealed tests do not rest on it: every network applied to sealed games was frozen before those games were parsed, and the Tenhou networks were trained on earlier years only. An auxiliary output head predicts final points in thousands so that the score component of Mahjong Soul's rank-point rule is likewise corrected. For games in which the converter selected the dealer's first draw, the 24 deal assignments are weighted by compatibility between the dealer's recorded hand and the selected tile, multiplied by the corresponding multivariate hypergeometric factor for duplicate tile kinds. Whenever the selected tile is a five and the four hands also contain a five of the same suit in the opposite colour, the converter's tie-breaking rule between red and plain fives cannot be inferred from the log; the deal correction for that hand is therefore set to zero. Because this exclusion depends solely on the unordered hands and the selected tile, and never on their assignment to the seats, Theorem 1 remains intact. The tie condition affects approximately 0.7% of games from that period (2,589 hands across 2,579 complete-log games and 16,240 hands across 16,190 old-format games).

**Mahjong Soul, old-format Jade logs.** The evaluated outcome is the reconstructed final score described in Section 4.12. In accordance with Proposition 2, chance nodes are grouped predictably into hands before South 4 and hands from South 4 onwards; nodes occurring after the first kan of any hand are omitted, and ura-dora indicators in non-final hands are left uncorrected (final-hand ura-dora are averaged within the reconstruction). All coefficients are set to unity, matching complete logs, and the seat-order correction uses the complete-log constants. No network was trained on old-format games. In the pre-registered blind test for these logs (Section 6.4), an earlier outcome, the **truncated score** (rank and points at the start of the final hand), was used alongside seven category–group coefficients and score-term coefficients fitted on complete-log games processed in old-format mode; Table 9 reports both versions.

### 4.12 Reconstructing the final score of old-format logs

The final hand of an old-format game is replayed identically to all preceding hands. When it concludes in a win, winners' concealed tiles, open melds and situational flags are recovered from the replay, and Mahjong Soul's ranked scoring rules (open tanyao, three red fives, double yakuman, no kiriage mangan) are applied using the initial dora indicator; point transfers, honba bonuses, riichi deposits and double-ron priority follow room rules. When the hand ends in an exhaustive draw, tenpai status is determined by whether a player's shanten equals zero after the last event. Final points equal hand-start points plus the net transfer minus riichi sticks committed during the hand, leaving unclaimed sticks unassigned (matching the complete-log convention), with ties broken by seat order.

Two quantities remain unobserved in the log: any kan-dora indicators revealed prior to the win (whose count is determined by kan types and timing) and, for riichi winners, the ura-dora indicators. Under a uniform wall, these indicators are drawn without replacement from the tiles unseen at the win, permitting exact enumeration of their joint distribution after grouping tile kinds by the han they contribute to each winner. Two observable features of the record modify this baseline distribution.

First, the game ended on this hand: we retain only indicator outcomes under which the room's termination rule (identical to Tenhou's, with 3 mismatches across 29.7 million Mahjong Soul hands with known score transfers) ends the game, and renormalise. Larger hands are more likely to push an opponent below zero points or to place the South 4 dealer in first position, so final hands are selected for high values. Without this condition the enumeration predicts 0.185 kan-dora and ura-dora han for the first winner of a final hand in the Throne Room, against 0.237 observed, an underestimate of 22%.

Second, kan-dora indicators are revealed during play, so the hands that go on to win are not a uniform sample with respect to them: winners who had not declared riichi hold more of the newly created dora than a uniform draw implies, and winners who had declared riichi before the reveal hold fewer (Table 5). Players keeping or calling the new dora, and opponents withholding the tiles a riichi hand needs once they have become dora, would both produce this pattern; Table 5 records the composition of winning hands only and separates these behaviours neither from one another nor from other selection of the hands that reach a win. We capture the association by tilting the kan-dora component by $`\exp(\theta\,k)`$, where $`k`$ is the count of new dora in the winner's hand, using one parameter $`\theta`$ per winner class and room, fitted across all non-final hands of complete-log games.

*Table 5. Players' response to revealed kan-dora indicators: wins after a kan in non-final hands of complete-log games, with one observation per kan-dora indicator revealed before the win. A winner's class is set by the timing of the riichi relative to the first kan-dora reveal of the hand, and every indicator of that hand is counted in that class. The uniform column is the expectation when the indicator is drawn uniformly from the tiles unseen at the win; $`\theta`$ is the fitted tilt, with its standard error in parentheses (from the information of the fitted model, not clustered by game); the fit reproduces the observed mean of its class by construction.*

| Room | Winner class | Indicators | New dora in the winner's hand, observed | Under a uniform draw | Observed ÷ uniform | $`\theta`$ (SE) |
|---|---|---:|---:|---:|---:|---:|
| Throne | No riichi | 300,144 | 0.445 | 0.419 | 1.062 | +0.036 (0.002) |
| Throne | Riichi declared after the reveal | 102,742 | 0.401 | 0.410 | 0.977 | −0.017 (0.004) |
| Throne | Riichi declared before the reveal | 56,684 | 0.395 | 0.412 | 0.957 | −0.031 (0.006) |
| Jade | No riichi | 21,059 | 0.429 | 0.421 | 1.018 | +0.011 (0.008) |
| Jade | Riichi declared after the reveal | 6,533 | 0.409 | 0.410 | 0.998 | −0.001 (0.017) |
| Jade | Riichi declared before the reveal | 3,482 | 0.367 | 0.407 | 0.901 | −0.075 (0.024) |

Let $`\tilde Y^{*} = E[Y \mid \text{record}]`$ denote the expected rank-point score given everything in the old-format log. By the tower property, $`E[\tilde Y^{*} - Y \mid X] = 0`$ for any variable $`X`$ contained in the log, so account averages of $`\tilde Y^{*}`$ are unbiased for true final-score averages. The **reconstructed score** $`\tilde Y`$ is the expected rank-point score under the conditional distribution just described. It coincides with $`\tilde Y^{*}`$ to the extent that this distribution is the true one: the enumeration over unseen tiles and the termination condition are exact, whereas the kan-dora tilt is a fitted model with three parameters per room, common to all players. How closely $`\tilde Y`$ approximates $`\tilde Y^{*}`$ is therefore an empirical question, examined on complete logs below. The luck correction does not depend on the answer: $`L`$ is computed from the chance nodes of the game alone and has zero mean whatever outcome it is subtracted from (Theorem 1), so the corrected old-format score is $`\tilde Y - L`$. The variance of the true score decomposes as $`\mathrm{Var}(\tilde Y^{*}) + E[\mathrm{Var}(Y \mid \text{record})]`$; the residual term, computed from the same conditional distribution, averages 105 squared rank points per seat over all old-format Jade games (104 on the account records up to 19 August 2024 used in Section 5.3). Games whose final hand could not be reconstructed are excluded: 667 of the 2,268,544 old-format games that reached this step (0.03%), of which 324 ended in a triple ron (the replay cache retains at most two winners), 327 admitted no indicator configuration consistent with game termination and 16 failed in the evaluation of the winning hand. The code also excludes a final hand that ends in a nagashi mangan; none occurred.

Evaluated on complete-log games processed as though they were old-format, the reconstruction error has a standard deviation of 12.2 rank points in the Throne Room and 10.8 in the Jade Room, and the reconstructed score correlates 0.997 with the true final score. True score variance matches reconstructed variance plus the residual expectation (23,709.5 versus $`23,563.3 + 146.2`$ in the Throne Room). The predicted kan-dora and ura-dora han of the first winner average 0.2373 against an observed 0.2375 in the Throne Room ($`z = 0.3`$), and 0.2592 against 0.2662 in the Jade Room ($`z = 2.8`$), where the tilt rests on 31,074 indicators against 459,570 in the Throne Room. The mean error over all seats (below 0.001 rank points in both rooms) is close to zero by construction, because the four seats' scores sum to a constant up to rounding, and it carries no information on bias; the comparison of predicted with observed han is the informative check, and it leaves a shortfall of 0.007 han in the Jade Room. A player whose response to revealed kan-dora differs from the room average would carry a reconstruction error of the corresponding sign; this has not been measured at account level.

---

## 5 Methodology II: from games to accounts

### 5.1 Estimand

For account $`i`$ and its $`g`$-th game, let $`\mathcal F_{g-1}`$ denote all information available before play begins (all preceding games of all players, the account's history and the identities of the four players at the table, excluding their seat assignment), and let $`\theta_i(g) = E[r_g \mid \mathcal F_{g-1}]`$ denote its pre-game expected placement vector. Over a window $`W`$ of $`n`$ games, the account's **window-average profile** is $`\mu_i(W) = n^{-1}\sum_{g \in W} \theta_i(g)`$. Under a linear scoring rule with rank weights $`w`$, the scalar estimand is $`w^\top \mu_i(W)`$ (plus the expected score term for Mahjong Soul). By the conditional statement of Theorem 1, $`E[\hat Y_g \mid \mathcal F_{g-1}] = E[Y_g \mid \mathcal F_{g-1}]`$ for every game, so averaging corrected scores across a pre-specified window yields an unbiased estimator of the window estimand. Under this definition, playing strength is defined purely through expected score under the stated rule, without reference to any baseline strategy or model; how an account achieves its score is irrelevant.

### 5.2 Multi-game sums and result-dependent stopping

**Theorem 6 (account level).** Let $`D_g`$ be account $`i`$'s total luck correction in game $`g`$ under a fixed linear scoring rule, let $`\mathcal F_{g-1}`$ be defined as above, and let $`N`$ be a bounded stopping time representing the number of games played, where the decision to play game $`g+1`$ may depend on any information in $`\mathcal F_g`$ (such as demotion or a losing streak). Then:

1. $`E[D_g \mid \mathcal F_{g-1}] = 0`$, and hence $`E[Z_g D_g] = 0`$ for every square-integrable $`\mathcal F_{g-1}`$-measurable predictor $`Z_g`$;
2. $`E\big[\sum_{g \le N} D_g\big] = 0`$;
3. $`E\big[(\sum_{g \le N} D_g)^2 - \sum_{g \le N} D_g^2\big] = 0`$.

*Proof.* Each $`D_g`$ is square-integrable. The within-game martingale $`M_n`$ in the proof of Theorem 1 has orthogonal increments (Theorem 2) bounded by $`C = 2 \max_k |\beta_k| \sup |f|`$, of which at most $`S`$ are non-zero, so $`E[M_n^2] \le C^2 E[S]`$ for every $`n`$, and Fatou's lemma gives $`E[L^2] \le C^2 E[S] < \infty`$. The walls and the seat order of game $`g`$ are drawn independently of $`\mathcal F_{g-1}`$ (Section 4.1), so Theorem 1 holds conditionally on pre-game information and, under assumption A4 (value functions are independent of game $`g`$), gives statement 1; the product $`Z_g D_g`$ is integrable by the Cauchy–Schwarz inequality. Let $`S_n = \sum_{g \le n} D_g`$. By statement 1, $`S_n`$ is a martingale, as is $`S_n^2 - \sum_{g \le n} D_g^2`$, whose increment $`2 S_{n-1} D_n`$ has zero conditional expectation. Because $`N`$ is a bounded stopping time, the optional stopping theorem (Williams, 1991, Section 10.10) yields statements 2 and 3. ∎

Statement 1 formalises the requirement that the correction removes random variation without absorbing skill. If a correction absorbed playing strength, stronger accounts would receive systematically signed corrections, rendering $`D_g`$ predictable from prior performance. Because statement 1 holds game by game, it can be tested directly using any pre-game predictor $`Z_g`$ without distortion from stopping or survivorship. Statements 2 and 3 apply specifically to cumulative sums. Dividing by a result-dependent game count $`N`$ biases per-account sample means for both raw and corrected scores by assigning disproportionate weight to short records that terminate after poor runs. Account-level diagnostics therefore operate on cumulative sums, while account-level inference relies on the methods introduced in Section 5.5.

### 5.3 Posterior for a single account

Let $`\bar x_i`$ denote the mean corrected score of account $`i`$ across $`n`$ games and let $`s^2`$ denote the within-account variance of a single corrected game. We adopt the normal–normal hierarchical model

```math
\bar x_i \mid \mu_i \sim \mathcal N(\mu_i, s^2/n), \qquad \mu_i \sim \mathcal N\big(m(n), V(n)\big),
```

where $`m(n)`$ and $`V(n)`$ are the mean and between-account variance of true playing strength **among accounts with at least $`n`$ games**, evaluated on their first $`n`$ games. Specifically, $`m`$ is the mean of their corrected averages and $`V`$ is the covariance between corrected averages over two halves of each account's record, split by playing day so that same-day games stay together. Both functions are smoothed over $`\log n`$ and estimated via two-fold account-level cross-fitting. The resulting posterior is normal with

```math
R = \frac{V}{V + s^2/n}, \qquad E[\mu_i \mid \bar x_i] = m + R(\bar x_i - m), \qquad \mathrm{Var}(\mu_i \mid \bar x_i) = V(1 - R) = R\,s^2/n .
```

Here $`R`$ is the classical test-theory reliability (Lord & Novick, 1968). The posterior probability that account A is stronger than account B equals $`\Phi\big((\hat m_A - \hat m_B)/\sqrt{d_A^2 + d_B^2}\big)`$, where $`\hat m`$ and $`d`$ denote posterior means and standard deviations. Conditioning the prior on $`n`$ accounts for length-dependent selection: accounts with long records form a narrower sub-population, with Throne Room $`V`$ declining from 28.2 points² at 200 games to 14.1 at 1,000 games and 8.7 at 3,000 games.

Throughout the paper, the single-game within-account variances (in squared rank points) are as follows: in the Throne Room, 23,329 raw and 12,064 corrected; in the Jade Room (final score, games up to 19 August 2024), 17,286 raw, 10,324 corrected from old-format logs and 9,333 corrected with complete information. The Jade raw variance equals the within-account variance of the reconstructed final score (17,182) plus the residual last-hand variance left by reconstruction (104 on these records; Section 4.12). The complete-information Jade variance is estimated on the 139,320 complete-log seats from 7,945 accounts; on those identical games, raw final scores have within-account variance 17,372, yielding a variance ratio of 0.537 with complete-log correction and 0.606 when old-format correction is applied (Section 7.8). All Jade population parameters in this section (length-indexed $`V`$ tables, decision-score priors, composite-score priors and regression coefficients) were estimated using the final score: at 1,000 complete games, $`V = 25.29`$ (95% interval 22.39–27.75), compared with 23.30 under the truncated score. Split-half covariances across 26,050 accounts with at least 100 games confirm that both outcomes measure the same underlying level, with a true-level correlation of 0.999 (95% interval 0.987–1.010; the estimate is a ratio of covariances that is not constrained to the range of a correlation, so its interval can pass 1).

For Tenhou, the blind-test account-level model uses the Fay–Herriot formulation of the same normal–normal hierarchy (Fay & Herriot, 1979), shrinking each account's empirical noise variance towards the pooled value and estimating $`m`$ and $`V`$ by restricted maximum likelihood within each evaluation cohort (accounts with at least 100, 200 or 500 past games), the cohorts on which the Tenhou tests are defined. The prior is therefore specific to a cohort, as on Mahjong Soul, but constant within it instead of varying smoothly with $`n`$; the smooth form was developed on Mahjong Soul after the Tenhou model had been built and was not carried back. Record length selects on Tenhou as well: in 2023–2024 the estimated standard deviation of true 7-dan points is 2.22 among accounts with at least 200 games, 1.96 with at least 500 and 1.71 with at least 1,000.

### 5.4 Pairwise comparison confidence and sample-size requirements

**Proposition 3 (average pairwise confidence).** Suppose the normal–normal model of Section 5.3 holds for a population with common reliability $`R`$. For two accounts drawn independently at random from that population, the expected posterior confidence of the more probable ordering equals the probability that this ordering is correct, and both equal

```math
\bar c(R) \;=\; \frac12 + \frac{1}{\pi}\arcsin\sqrt{R} \;=\; \frac12 + \frac1\pi \arctan\sqrt{\frac{R}{1-R}} .
```

Moreover, the proportion of account pairs achieving posterior confidence of at least $`c`$ is $`2\big[1 - \Phi\big(\Phi^{-1}(c)\sqrt{(1-R)/R}\big)\big]`$.

*Proof.* See Appendix C. The equality of expected confidence and accuracy is the calibration of a correctly specified Bayesian model, while the closed form follows from Sheppard's (1899) bivariate normal orthant probability. ∎

**Corollary 1 (games required for a fixed population).** Within a fixed population having true-level variance $`V`$, the number of games per account required to attain average pairwise confidence $`c`$ is

```math
N(c) \;=\; \frac{s^2}{V}\,\tan^2\!\Big(\big(c - \tfrac12\big)\pi\Big).
```

Substituting corrected scores for raw scores preserves $`V`$ while replacing $`s^2_{\text{raw}}`$ with $`s^2_{\text{cor}}`$, thereby dividing the required sample size for **any** target precision by $`s^2_{\text{raw}}/s^2_{\text{cor}}`$, the reciprocal of the within-account variance ratio.

*Proof.* Inverting Proposition 3 gives $`\arcsin\sqrt R = (c - \tfrac12)\pi`$, hence $`R/(1-R) = \tan^2((c-\tfrac12)\pi)`$; substituting $`R/(1-R) = Vn/s^2`$ completes the derivation. ∎

Corollary 1 isolates the pure sample-size gain attributable to luck correction under the assumptions of Section 5.3 (normally distributed true levels, a common within-account variance and independent games). By contrast, the empirical resolution curves presented in Section 7.8 evaluate $`V(n)`$ across accounts attaining length $`n`$, combining the narrowing of long-record populations with individual precision gains; those curves therefore reflect observed resolution at each record length alongside selection effects, and should not be read as games saved.

Proposition 3 and the pairwise probabilities of Section 5.3 treat the records of two accounts as independent. Games that the two accounts played at the same table are not: the scores of two seats in one game are negatively correlated (about $`-1/3`$ for a zero-sum score, raw or corrected), so that if a share $`q`$ of two equally long records was played together, the variance of the difference between the two averages is $`1 + q/3`$ times the sum of the two variances. The pairwise confidences reported in this paper omit this factor. It is close to 1 for most pairs in a large room and grows for pairs who meet often.

### 5.5 Inference under stopping

Two complementary methods handle stopping behaviour according to their respective guarantees. Under a fixed prior specified independently of the data, a stopping rule depending solely on observed outcomes leaves the likelihood, and hence the posterior, unaltered (Berger & Wolpert, 1988). Because our prior is indexed by record length, and length itself correlates with outcomes under result-dependent stopping, the posterior uses length information twice (Appendix C illustrates this with a two-type example in which an exact posterior of 0.75 inflates to 0.90). We therefore treat the length-indexed posterior as an empirical predictor whose calibration is checked on future games (Section 7.6). For formal superiority claims ("account A is stronger than account B"), we employ anytime-valid confidence sequences that maintain coverage simultaneously across all stopping times: the asymptotic Gaussian-mixture confidence sequence of Waudby-Smith et al. (2024, Proposition 2.5) serves as the primary frequentist tool in large samples, complemented in simulation by the non-asymptotic predictable plug-in empirical-Bernstein sequence of Waudby-Smith and Ramdas (2024) for bounded variables (on real data, corrected scores can exceed raw score bounds, requiring explicit bounds on corrected outcomes). Ordinary fixed-sample central-limit intervals lack validity under stopping and are reported strictly as benchmarks.

### 5.6 Sampled records

Because the Jade Room archive captures roughly 13% of all room games, an account with $`n`$ sampled games corresponds to an estimated complete record of $`N = n/p`$ games. To produce complete-record estimates for Jade accounts, we evaluate the population prior tables at the sampled count $`n`$ while scaling the observation noise to the complete length $`N = n/p`$. This conversion was checked by thinning complete Throne Room records to 13% and comparing both interval coverage and split-half noise ratios (0.90 to 1.08). A more complex conversion attempting to transfer a drift model fitted on sampled records to complete records failed the thinning check (70.9% coverage at nominal 80%) and was discarded. All Jade metrics reported for complete records rely on this conversion, as complete Jade histories were unavailable for direct testing. A figure quoted for a Jade record of $`N`$ complete games (Tables 15 and 16) therefore describes an account whose complete record is available and corrected; it is not the precision of the $`n = pN`$ sampled games held in the archive, which Section 7.8 reports beside it.

### 5.7 The decision layer

**Identity.** Let population-average play define a baseline policy, let $`Q(I, a)`$ denote the expected final score after taking action $`a`$ at information set $`I`$ under baseline continuation play, let $`V(I)`$ be the policy-weighted average of $`Q(I, a)`$, and define the advantage $`A(I,a) = Q(I,a) - V(I)`$. Against opponents drawn from the room population, the expected score difference between an account's strategy and baseline equals the expected sum of its per-decision advantages, following the performance-difference lemma of reinforcement learning (Kakade & Langford, 2002). Because baseline values already average over future chance events and opponents' responses, those terms contribute zero in expectation along any trajectory. This identity anchors decision quality directly to expected game outcomes while avoiding reliance on conformity to any reference agent or expert. It is the theoretical reference for the score defined below, which is fitted to observed play and covers discard and riichi decisions only.

**Network.** A Perceiver-style architecture (Jaegle et al., 2021; width 128, four layers, four attention heads) takes as input solely the deciding player's observable state: concealed tiles and open melds, full discard histories with turn order and tsumogiri flags, riichi declarations, opponents' melds, visible dora indicators, scores, round, dealer, turn, remaining wall count, own shanten and effective-tile counts, and G3's hand-start rank distribution. A policy head predicts population action probabilities over all legal discards (with or without riichi), while a value head predicts the hand-end rank distribution for each action, trained by cross-entropy on the realised action using G3's next-hand-start distribution as target (or final ranks on the last hand). The value head is thus fitted to observed play: it estimates the outcome that followed an action when players chose it, under their own continuation, and approximates the baseline-continuation value of the identity without the identity's guarantee (Section 7.9). Each decision's advantage equals the value of the chosen action minus the policy-weighted average. Although call decisions were also modelled, they were omitted from the score because including them degraded predictive accuracy.

**Isolation.** Evaluated accounts were partitioned into two groups by hashing their account identifier. Network $`g`$ was trained exclusively on games containing zero accounts from group $`1-g`$ and scored only accounts in group $`1-g`$, guaranteeing that no account was ever evaluated by a network exposed to any of its past or future games. An audit confirmed 0 overlap violations across 1,415,300 scored (game, seat) pairs, with each network trained on approximately 2.0 million games.

**Scores.** An account's game-level **decision score** is the sum of its per-decision advantages weighted by the room's rank weights, averaged across games to obtain an account-level score. The **composite score** $`S`$ combines the decision score with 26 playing-style statistics (calling, riichi, winning and deal-in rates alongside efficiency and defence counts) via account-level cross-fitted ridge regression; $`S_0`$ uses the 26 style statistics alone. Incorporating the decision score as a second noisy measurement extends the normal–normal model of Section 5.3 to a bivariate normal posterior over the record average and decision score, with population variances, covariance and noise variances estimated on the room population.

**Evaluation.** Accounts that remain active in the Throne Room exhibit survivorship selection: in their final games prior to exiting, their luck corrections averaged $`-16.9`$ points per game, indicating departure following unfavourable luck. Split-half correlations on raw records therefore understate true skill dispersion. Accordingly, every decision-layer evaluation uses a forward-looking design: predictors are computed strictly from an account's first $`N`$ games, outcomes are the corrected scores of all subsequent games, and every account exceeding $`N`$ games is retained, so that no account is selected by its later record. An account enters only if it played beyond its first $`N`$ games, and accounts are weighted by their number of later games, so the results describe accounts that kept playing, in proportion to how much they played. Performance is quantified by predictable variance (the squared covariance between predictor and future corrected score divided by predictor variance, weighted by future game count), expressed as a share of true-level variance. This quantity is the same whether a predictor points in the right direction or the wrong one, and it does not measure calibration; the direction of each predictor is shown by the signed comparisons of Section 7.9.

### 5.8 The four-part report

To separate mathematically guaranteed estimates from model-based predictions, the account-level tool outputs four distinct components:

1. **Record only:** the normal–normal posterior for the window-average level based solely on luck-corrected scores (Section 5.3), accompanied by 80% and 95% intervals and the account's percentile among accounts of matching record length.
2. **With decision information:** the bivariate posterior incorporating the decision score or composite score (Section 5.7).
3. **Next level:** an account-cross-fitted forward regression predicting corrected scores over the next $`K`$ games from past record and decision features, with coefficients varying smoothly in $`\log N`$ ($`K = 100`$; for Jade also $`K = 25`$ when fewer than 260 sampled games exist, with no output below 100 sampled games).
4. **Change:** the estimated shift between the most recent 500 games and the preceding 500 games using a pooled drift variance; whenever the pooled drift variance is indistinguishable from zero, the report concludes that no change is detectable in place of reporting a directional probability.

---

## 6 Validation design

### 6.1 Nine claims

The empirical validation is structured around nine specific claims, each paired with its own evidence and acceptance criterion, written before the corresponding data were examined (Table 6).

*Table 6. Validation claims, supporting evidence and corresponding results sections.*

| | Claim | Evidence | Section |
|---|---|---|---|
| C1 | Logs are parsed accurately and unseen-tile counts are exact | Conservation of all 136 tiles at every event; recomputation of win payments and hand transitions; seed-based wall reconstruction; truncation invariance; independent re-implementations | 7.1 |
| C2 | Next revealed tiles follow the uniform law over unseen tiles | State-stratified calibration of every chance node; whole-wall uniformity tests; sealed-year checks | 7.2 |
| C3 | Corrected scores are unbiased for every strategy and value function | Theorem 1; exhaustive toy game; planted-error detection; real-game zero-mean and orthogonality checks | 4.4, 7.3 |
| C4 | Luck correction reduces score variance by measurable, category-specific amounts | Variance ratios on held-out and sealed games across metrics and node categories | 7.4 |
| C5 | Luck correction removes chance without absorbing skill | Pre-game unpredictability (Theorem 6, statement 1); account-level sum identities (Theorem 6, statements 2 and 3); synthetic accounts | 7.5 |
| C6 | Account-level intervals maintain calibrated coverage | Stopping-time coverage in simulation; coverage and pairwise calibration on sealed future games | 7.6 |
| C7 | Corrected estimates predict future outcomes more accurately than raw estimates | Out-of-time prediction of sealed raw and corrected scores | 7.7 |
| C8 | Corrected estimates outperform dan, rating and stable dan | Same out-of-time race against platform indicators; simulated league with known true levels | 7.7 |
| C9 | Practical limits of resolution and comparability are quantified | Resolution tables; within-account comparisons across dan levels; rank reversals across scoring rules; overlap among dan cohorts | 7.8, 7.10 |

### 6.2 Exhaustive toy game and planted errors

We construct a toy game with 12 tiles (three kinds, four copies each) played by two or three players holding two-tile hands across five or six draw rounds, with and without a dora indicator, where a pair or triplet completes a hand. All 34,650 wall permutations and action paths are enumerated exactly without Monte Carlo error. Twenty random strategy profiles and nine deliberately unusual deterministic profiles (strategies that depend, for example, on the parity of the number of discards or on the last discarded tile) are paired with four value-function families: $`f \equiv 0`$, a random function, the exact conditional expectation, and the exact conditional expectation plus noise. For every combination we evaluate (a) the difference between corrected and raw expectations, (b) the conditional mean of each node correction at every pre-node state, (c) covariances between distinct nodes, (d) the variance ratio, and (e, f) the exact identities of Theorems 2 and 3.

Next, we deliberately plant implementation errors: a value function that accesses the next wall tile; an unseen-tile count understated by one for a single tile kind; opponents' concealed hands counted as unseen; a sign-reversed correction; corrections at opponents' decision nodes under an assumed strategy (alongside a control using the true strategy); and an indicator placed too late (both when players react to it and when they ignore it) or too early. A separate Monte Carlo study of one million simulated players stopping upon breaching a lower score threshold checks Theorem 6. Parallel errors (a look-ahead draw network, treating opponents' hands as unseen, sign reversal and in-sample training) were also planted in the full Tenhou pipeline.

### 6.3 Synthetic accounts and simulated league

Real games were reassembled into synthetic accounts under three designs: random assignment, controlled mixtures of seats drawn from two pre-game dan strata in known proportions, and realistic stopping rules triggered by demotion or target achievement. Because each synthetic account possesses a known expected score, bias, interval coverage and skill preservation can be evaluated directly under genuine game noise. In addition, a simulated league of 4,000 players with known true levels (seed 20261205) was run under Tenhou promotion, demotion and voluntary stopping rules, using game noise calibrated to Phoenix-room logs and an assumed 45% variance reduction for corrected scores, comparing rankings from current dan, stable dan, raw and corrected averages and raw and corrected posteriors against ground truth. Finally, a resampling simulator under the same rules and assumed true-level standard deviations between 0.015 and 0.06 rank units (four simulated populations per setting) quantifies upward bias at the top of ranked lists.

### 6.4 Blind tests with frozen plans

The 2025–2026 records from both platforms were counted but remained unparsed until all methods, parameters and evaluation scripts were frozen and recorded with SHA-256 hashes (Tenhou: 13 files, 47.34 MB; Mahjong Soul: 26 files, 112.51 MB). Because these digests were stored within the project's own files rather than deposited in an external public registry, registration is internal and its timing rests on the project's records; we refer to the tests as pre-registered in this sense. Each platform underwent three tests:

* **Test 1 (game level).** Replay error rate below 0.05%; uniformity calibration SD within $`[0.95, 1.05]`$; variance ratio within pre-specified bands (Tenhou average rank $`[0.48, 0.54]`$, 7-dan $`[0.49, 0.55]`$, 10-dan $`[0.50, 0.56]`$; Throne $`[0.49, 0.56]`$; Jade old format $`[0.59, 0.66]`$); category means satisfying $`|z| < 3`$ and inter-category correlations below 0.01; pre-game unpredictability achieving out-of-sample $`R^2 \le 5 \times 10^{-4}`$ and $`|z| < 2.5`$; and Theorem 6 identities satisfying $`|z| < 2.5`$.
* **Test 2 (prediction race).** Development-period estimates predict sealed outcomes. On Tenhou, at the primary thresholds (at least 200 past and 100 future games, and at least 500 past and 100 future games), the corrected hierarchical posterior was required to achieve significantly lower weighted mean squared error on raw 7-dan points than the raw posterior, end-of-period dan, end-of-period rating and stable dan (lower 95% bound above 0 across 1,000 account bootstrap replicates), maintain strict ordering across pre-game dan cohorts, and achieve a confidence-sequence width ratio below 0.78. On Mahjong Soul, the corrected record was required to outperform the raw record and the full model-augmented estimate to outperform the corrected record in the Jade Room; for the Throne Room, whose sealed window spans five weeks, all comparisons were reported.
* **Test 3 (calibration).** Coverage of 80% and 95% intervals within $`[75\%, 85\%]`$ and $`[90\%, 98\%]`$ (Throne 95% band $`[90\%, 99\%]`$; Jade $`[77\%, 83\%]`$ and $`[92\%, 98\%]`$); calibration slopes with confidence intervals covering 1 (reporting multi-year drift where present); and empirical ordering accuracy for pairs with predicted confidence at least 0.70 lying within two standard errors of the predicted probability.

Seven deviations and implementation errors occurred across execution and subsequent audit; items 3–6 were identified during an independent review conducted after unsealing with an AI tool that had written none of the code (see Use of AI tools), and item 7 in a later re-analysis:

1. **Frozen-script interface errors.** On both platforms, frozen evaluation scripts contained interface bugs that surfaced only upon execution (one missing argument in Tenhou feature extraction; two bugs in the Mahjong Soul account-level stage). Wrapper scripts bypassed these faults without altering any frozen file, and all frozen hashes matched after execution (13/13 on Tenhou; 26/26 on Mahjong Soul).
2. **Jade Room data defect.** Account-level blind testing in the Jade Room could not be completed because of the seat-linkage break uncovered during testing (Section 7.11). After excluding the affected period, Jade parameters were re-estimated and re-evaluated on January–August 2024; because those games belong to the development window, that re-evaluation is not blind.
3. **Tenhou script departures from plan.** The frozen Tenhou script departed from its written plan in four respects: pre-game unpredictability used only earlier 2025 games (raw and corrected means, game count and dan) in place of 2023–2024 history and rating; future single-game noise for intervals and pairwise confidences was estimated from the 2025 results themselves; linear calibration of dan, rating and stable dan was fitted out-of-fold on 2025 outcomes (favouring those baselines); and the Theorem 6 check restricted entry to accounts reaching 60 games in 2025, conditioning on future play. Post-unsealing re-analyses adhering strictly to the written plan (2023–2024 noise, entry at 50 games and planned features including rating) altered no conclusion (Sections 7.5 and 7.6).
4. **Uncentred Throne seat-order term.** The frozen Mahjong Soul script omitted centring on the score component of the seat-order correction, causing the Throne zero-mean check to fail (Section 7.3).
5. **Converter-regime and red-five tie rules.** The initial Mahjong Soul pipeline inferred the dealer-draw converter regime from tiles across all hands of a game, and its deal weights were exact only for certain converter tie-breaking conventions between red and plain fives (Sections 3.1 and 4.11).
6. **Edits after freezing.** The Mahjong Soul plan text was subsequently edited in place; although its original frozen hash remains recorded, the frozen text can no longer be shown. The account-level evaluation module listed in both Mahjong Soul manifests was revised during the re-estimation on reconstructed final scores (Section 4.12); its frozen version is published beside the manifests. All other files in the second Mahjong Soul manifest and all 13 Tenhou manifest files continue to match their frozen digests; the parameter file in the first Mahjong Soul manifest was superseded by the re-estimated version.
7. **Reference distribution of the unpredictability statistic.** The criterion $`|z| < 2.5`$ of Test 1 treated the account-clustered statistic as standard normal. Under the null hypothesis the statistic is centred below zero and, on Mahjong Soul, more dispersed, so the criterion did not have the error rate it was written for; a permutation reference was added after unsealing (Section 7.5).

---

## 7 Results

### 7.1 Replay integrity and tile conservation (C1)

*Table 7. Replay and integrity checks. "Mismatch" denotes any discrepancy between a recomputed quantity and its recorded value.*

| Check | Tenhou Phoenix (2009–2024) | Mahjong Soul (2019–2024) |
|---|---|---|
| Games, events and chance nodes replayed | 2,321,348 games; 2.46 billion events; 1.19 billion chance nodes | 3,070,224 games; 32.3 million hands; 3.21 billion events; 1.54 billion chance nodes |
| Event-level conservation of all 136 tiles | 0 errors; 1 internally inconsistent game excluded | 0 parse failures; 301 games (0.0098%) with engine errors classified and excluded |
| Recomputation of win payments | 20,949,360 wins, 0 mismatches; ura-dora han across 8.37 million wins, 0 mismatches | — (old-format logs omit payments) |
| Hand-to-hand transitions and final ranks | 22.52 million transitions, 0 mismatches; final ranks of 1 game unexplained | 29.73 million transitions predicted, 3 mismatches |
| Seed-based wall reconstruction | 2,320,518 games (830 games from 2009 lack a seed), 24,790,476 hands: dice, 99.2 million dealt hands, 1.15 billion draws, all replacement draws and indicators, 0 mismatches | Unavailable (no seeds published) |
| Independent re-implementation | Wall positions re-derived for 16,000 games from 2019, 0 differences; win payments re-queried across 20.66 million wins, 0 differences | Throne 2021 (40,805 games, 432,924 hands) re-parsed independently: identical aside from 18 merged third wins |
| Truncation invariance | States and chance-node inputs from every prefix of sampled games match full replays | Same check verified on Mahjong Soul archives |
| Sealed games | 2025: 178,897 games, 0 errors; 2026: 12,188 games, 0 errors | Throne 2026: 4 engine errors of 23,182 (0.017%); Jade 2025–2026: 0 of 1,020,366 |

Tenhou logs include the shuffle seed for every game except 830 games from 2009 in our data. In Tenhou's shuffling procedure, a Mersenne Twister generator (Matsumoto & Nishimura, 1998) is initialised from the seed, blocks of its output are hashed with SHA-512, and the resulting digests determine the walls of all hands in the game. Our re-implementation of this procedure reproduced the recorded deals, draws and indicators of every seeded game without a single mismatch (Table 7).

Requiring exact agreement across millions of transitions also established fine-grained platform rules empirically. On Tenhou, for instance, the tenpai-stop rule applies strictly to exhaustive draws from June 2010 onwards, double rons award honba and deposits to the first winner, and exactly zero points does not end the game. On Mahjong Soul, replay auditing revealed that converted event streams attributed calls to the calling seat in place of the discarder and swapped closed-kan and added-kan labels in old-format logs; both defects were corrected in the replay cache.

### 7.2 Uniformity calibration of chance nodes (C2)

At every chance node, the realised tile is compared against its conditional probability $`n_t(c)/\lvert U_t\rvert`$, aggregated into cells defined by node type, turn, the drawer's state (closed or open, riichi status) and the number of opposing riichi declarations, stratified by each of the 37 tile kinds. Each cell yields a standardised residual $`z`$ that follows an approximate standard normal distribution under assumptions A1–A3.

![Figure 3](figures/fig03_uniformity_z.png)

*Figure 3. Calibration across 1.19 billion Tenhou chance nodes (2009–2024). (a) Standardised residuals for the 4,258 cell × tile-kind combinations with expected variance at least 5, plotted against the standard normal density. (b) Normal quantile plot. Data: [`results/paper/fig03_uniformity_z.csv`](../results/paper/fig03_uniformity_z.csv).*

On Tenhou, the standardised residuals have mean $`+0.0024`$ and standard deviation 0.9962 (Figure 3), with 10 cells exceeding $`|z| = 3`$ against 11.5 expected and 1 cell exceeding $`|z| = 4`$ against 0.27 expected. Annual standard deviations range from 0.983 to 1.031. Reconstructed walls permitted a stronger whole-wall test of assumption A1 independent of play: the $`136 \times 136`$ contingency table of tile identity against wall position yields $`\chi^2 = 18{,}290`$ on 18,225 degrees of freedom ($`p = 0.37`$), the $`136 \times 34`$ table by tile type (34 types, pooling red and plain fives) gives $`\chi^2 = 4{,}440`$ on 4,455 degrees of freedom ($`p = 0.56`$), and the dice rolls are uniform and independent (joint test $`p = 0.80`$). The whole-wall suite comprises 38 statistics ([`results/wall_checks/uniformity_headline_pooled.csv`](../results/wall_checks/uniformity_headline_pooled.csv)). Two have $`p`$-values below 0.05, against 1.9 expected by chance: the largest of 135 lagged tile-type pair statistics (lag 60, $`|z| = 3.68`$; $`p = 0.031`$ after Bonferroni adjustment over the lags) and the uniformity of the first die ($`p = 0.035`$; second die $`p = 0.24`$). Neither stays below 0.05 once the 38 statistics are adjusted for. In the opposite tail, the test of independence between the two dice lies closer to its expectation than chance usually gives ($`\chi^2 = 9.0`$ on 25 degrees of freedom, lower-tail $`p = 0.0014`$).

On Mahjong Soul, initial calibration failed severely (residual SD 15.6), revealing a log-converter artefact: in complete logs up to 23 May 2023 and in all old-format logs, the dealer's first logged "draw" is always the highest tile in sorted order among the dealer's 14 starting tiles. Examined day by day, the fraction of Throne Room hands in which the dealer's first draw was at least as high as every other tile in hand stood at 1.0000 through 23 May 2023, fell to 0.2044 on 24 May, and settled near 0.085 (the uniform chance level) from 25 May onwards, confirming that the converter changed during 24 May. In raw archives from 2022, 100% of dealers' first draws were their highest tile whereas the next seat's first draw remained uniform; in 2024 both were uniform. Excluding this artificial node and adjusting the unseen-tile counts for the initial dora indicator brought the residual SD to 1.0006 for complete logs and 1.0095 for old-format logs.

One apparent anomaly was carried forward for blind verification. Across 2009–2024, the three of circles occurred 0.8% less frequently than expected among revealed ura-dora indicators; however, across all reconstructed walls (revealed or unrevealed) the deficit was 0.34%, consistent with finite-sample wall fluctuation. The pre-registered check on sealed Tenhou games showed no statistically significant deficit (2025: $`-1.1\%`$, $`z = -1.62`$; 2026: $`-2.5\%`$, $`z = -0.94`$). Both sealed estimates have the sign of the development figure, so the check finds no significant replication without ruling out a deficit of that size among revealed indicators; the whole-wall count, which shows no deficit beyond finite-sample fluctuation, remains the evidence that the shuffle itself is sound. Across all sealed datasets, calibration SDs fell inside the pre-registered $`[0.95, 1.05]`$ band: 0.9984 (Tenhou 2025), 0.9797 (Tenhou 2026), 1.0292 (Throne 2026), 0.9843 (Jade 2025) and 0.9955 (Jade 2026).

### 7.3 Exactness on the toy game and detection of planted errors (C3)

![Figure 4](figures/fig04_toy_exact.png)

*Figure 4. Exhaustive toy game: ratio of corrected to raw score variance across four value-function families in four game settings (mean and range across 20 random strategy profiles). Data: [`results/paper/fig04_toy_exact.csv`](../results/paper/fig04_toy_exact.csv).*

Across all settings, strategy profiles, seats and value functions in the exhaustive toy game, the maximum discrepancy between corrected and raw expectations was $`2.1 \times 10^{-16}`$, the maximum conditional mean of any node correction at any pre-node state was $`2.3 \times 10^{-13}`$, the maximum covariance between distinct nodes was $`4.3 \times 10^{-16}`$, and the maximum deviation from the variance identities of Theorems 2 and 3 was $`9.0 \times 10^{-14}`$, confirming exactness to machine precision. Changing the value function altered only the variance (Figure 4): $`f \equiv 0`$ gave a variance ratio of exactly 1; a random value function inflated the ratio to 1.3–3.3 (3.8 with the unusual deterministic profiles); and the exact conditional expectation reduced the ratio to 0.15–0.40 (0.006–0.44 including the unusual profiles), achieving the minimum across all four families.

*Table 8. Detection of planted errors in the toy game. Bias is reported in score points and as a percentage of single-game standard deviation.*

| Planted error | Bias | Detected by |
|---|---|---|
| Value function accesses next wall tile | 0.46 points (13% of SD) | Expectation difference, conditional means, node covariances |
| Unseen count understated by one for one kind | 0.02–0.06 | Same |
| Opponents' concealed hands counted as unseen | 0.04–0.05 | Same |
| Sign of correction reversed | None | Variance only: ratio rises $`0.17 \to 3.49`$, matching $`1 + 3(1 - 0.17)`$ |
| Opponents' decisions corrected with an assumed strategy | 0.08–0.09, with *lower* variance (0.134 vs 0.170) | Expectation difference, conditional means, node covariances |
| Opponents' decisions corrected with the true strategy (control) | None | — |
| Indicator placed late, players act on it | 0.02–0.06 | Expectation difference, conditional means, node covariances |
| Indicator placed late, players ignore it | None | Node covariances only |
| Indicator placed early (control) | None | — |

Every planted error triggered at least one diagnostic, highlighting two design principles for the full pipeline. First, greater variance reduction is insufficient to establish estimator validity (correcting opponents' decisions under a misspecified policy reduced variance further than the unbiased estimator), so every model revision had to clear zero-mean and pre-game unpredictability tests alongside variance evaluation. Second, a reversed correction sign escapes all mean-based checks and is exposed only through held-out variance ratios.

All analogous errors planted in the full Tenhou pipeline were similarly caught. Treating opponents' hands as unseen raised cell residual SDs to 5.09 and 3.91 (maximum $`|z| = 22.3`$); granting a draw network access to the next draw reduced the draw variance ratio from 0.561 to 0.506 while driving residual SDs to 9.89 and 7.56 and consecutive-draw correlations to $`z = 49.0`$; and reversing the correction sign inflated the variance ratio to 2.36 while leaving calibration residuals unchanged. On sealed Tenhou 2025 games, all five category means satisfied $`|z| \le 0.002`$, the largest inter-category correlation was 0.0038, and the four seat corrections in each game summed to zero within $`8.84 \times 10^{-7}`$ (Theorem 4). The category means are pooled over the four seats of every game; because the four seat corrections of a game sum to zero, they are zero by construction for rank-based scores. These figures therefore confirm that the zero-sum structure is implemented as specified. They do not test unbiasedness for particular groups of players, which is the task of the pre-game unpredictability tests of Section 7.5.

On sealed Throne 2026 games, the variance ratio and orthogonality tests passed, whereas the zero-mean test failed on the seat-order term ($`z = -6.83`$). Inspection showed that the frozen script omitted subtracting the four-seat average from the score component of the seat-order correction, a centring step present in the development pipeline. Because the omitted mean is a constant ($`-0.0121`$ points per seat per game across both cross-fitting folds: $`-0.012151`$ and $`-0.012138`$), every account's corrected score shifted uniformly without affecting any inter-account comparison. Restoring the centring step in a post-unsealing re-analysis reduced every category mean to $`|z| \le 0.001`$ while leaving the variance ratio unchanged at 0.5047; excluding the two sealed games whose converter regime had been misclassified by the initial pipeline altered no reported value. Centring is now consolidated in a single code path.

### 7.4 Variance reduction by room, metric and node category (C4)

![Figure 5](figures/fig05_sealed_variance_ratio.png)

*Figure 5. Single-game variance ratios (corrected divided by raw) on sealed datasets, with 95% jackknife intervals where computed. Shaded bands show pre-registered acceptance ranges. Data: [`results/paper/fig05_sealed_variance_ratio.csv`](../results/paper/fig05_sealed_variance_ratio.csv).*

*Table 9. Single-game score variance ratio $`\mathrm{Var}(Y - L)/\mathrm{Var}(Y)`$. Uncertainties (±) denote one jackknife standard error; square brackets give the reciprocal equivalent-game multiplier. The final row reports a within-account ratio and is not directly comparable with the overall ratios above. In the row for the reconstructed Jade score, the numerator is the variance of the corrected reconstructed score and the denominator the estimated variance of the true final score (reconstructed variance plus the residual variance of the final hand); the text below gives the ratios under the two other choices. The frozen Mahjong Soul script computed no standard errors, so the sealed Throne entry and the truncated-score Jade entries are given without them.*

| Room and metric | Development evaluation | Sealed blind test |
|---|---|---|
| Tenhou, average rank | 0.501 (2023–2024) | 0.5034 ± 0.0011 (2025) [1.99×] |
| Tenhou, 7-dan net points | 0.515 | 0.5156 ± 0.0012 [1.94×] |
| Tenhou, 10-dan net points | 0.520 | 0.5207 ± 0.0013 [1.92×] |
| Throne, rank-point score (Saint 2) | 0.518 (2019–2024, cross-fitted) | 0.5047 (2026) [1.98×] |
| Jade, truncated score, old-format logs (pre-registered outcome) | 0.623 (2021–2024); 0.6224 (Jan–Aug 2024) | 0.6203 (2025), 0.6204 (2026) [1.61×] |
| Jade, final score reconstructed from old-format logs | 0.5929 ± 0.0003 (2021–2024); 0.5923 ± 0.0005 (1 Jan – 19 Aug 2024) | 0.5904 ± 0.0005 (2025), 0.5904 ± 0.0016 (2026), post-unsealing re-analysis [1.69×] |
| Jade, final score, complete logs (within-account) | 0.537 (41,497 complete-log games; 0.606 under old-format information on identical games, Section 7.8) | — |

Every sealed variance ratio landed within its pre-registered acceptance band (Figure 5, Table 9) and stayed within 0.015 of its development value. Using the reconstructed final score (Section 4.12) with all coefficients equal to one and the identical frozen correction tables yielded a Jade variance ratio of 0.593 in development and 0.590 across both sealed years, taking the true final-score variance (reconstructed variance plus residual last-hand variance) as denominator (using reconstructed variance alone gives 0.594 on both sealed years). The numerator is the variance of the reconstructed score minus the correction. Adding the residual last-hand variance to the numerator as well gives the variance of the true final score minus the same correction, and a ratio of 0.596 on both sealed years (0.599 in development). The step from 0.596 to 0.590 is the averaging of the final hand's unrecorded indicators inside the reconstruction: a removal of chance, but not a chance-node correction. On Mahjong Soul, applying the Tenhou networks zero-shot already achieved a Throne average-rank variance ratio of 0.517, with cross-fitted fine-tuning providing a modest additional gain to 0.507.

*Table 10. Ablation of value-function components on Tenhou (average rank, 2023–2024 evaluation games; jackknife SE 0.0007).*

| Level | Modification | Variance ratio |
|---|---|---:|
| L0 | Hand-built baseline: small networks (0.16 million parameters) over coarse drawn-tile classes | 0.5452 |
| L1 | Draw network expanded to width 1,024 and depth 6 | 0.5153 |
| L4F | Upgraded deal network | 0.5133 |
| L5 | Draw network trained on doubled dataset (37.3 million states) | 0.5012 |

Refining draw candidates from 12 classes to all 37 tile kinds and supplying full-table input features each shifted the variance ratio by at most 0.0005; among these refinements the size of the training set mattered most. As shown in Figure 6, each doubling of training states lowered the draw variance ratio by roughly 0.013 with no evident plateau at 37.3 million states, indicating that the 50% reduction achieved here has not yet reached the ceiling of the estimator. Increasing network capacity at fixed training size offered no benefit: a width-512, depth-4 network was as good as or better than width 1,024 and depth 6.

![Figure 6](figures/fig06_learning_curve.png)

*Figure 6. Learning curve of the draw value function: draw-term variance ratio on 60,000 Tenhou games from 2023 versus training-state count (2009–2022), with 95% intervals. Data: [`results/paper/fig06_learning_curve.csv`](../results/paper/fig06_learning_curve.csv).*

![Figure 7](figures/fig07_category_share.png)

*Figure 7. Share of total correction variance contributed by each chance-node category on Tenhou 2024 (7-dan net points) and Mahjong Soul Throne 2024 (rank-point score). Data: [`results/paper/fig07_category_share.csv`](../results/paper/fig07_category_share.csv).*

Draws account for 89.4% of total correction variance on both platforms, followed by ura-dora (4.9%–5.0%), deal assignment (4.8%), dora and kan-dora indicators (0.9%), and a negligible share from seat order (Figure 7). The largest inter-category correlation was 0.0023 on Tenhou and 0.0030 in the Throne Room, and on the L5 evaluation set the five individual reductions sum to 49.94 percentage points against 49.91 jointly, corroborating Theorem 2. Because the deal term removes only the assignment of the four dealt hands across seats (Lemma 2) while holding the four hands themselves fixed, its 4.8% share of correction variance uses a different denominator from MJ-DLVAT's 3.1% reduction in raw variance via deal resampling (Ogami et al., 2024), so the two percentages are not directly comparable.

Each category's correction also agrees with intuitive, player-visible indicators of the same luck component, showing correlations of 0.42 to 0.51 in magnitude with the expected sign (Table 11).

*Table 11. Correlations between node-category corrections and observable game-level luck indicators (Tenhou 2024).*

| Correction component | Observable indicator | Correlation |
|---|---|---:|
| Deal | Mean starting-hand shanten | −0.505 |
| Dora indicators | Dora tiles in starting hands | +0.462 |
| Draws | Number of wins by self-draw | +0.466 |
| Ura-dora | Ura-dora tiles in winning hands | +0.423 |
| Total | Win rate after reaching tenpai | +0.459 |

*Example 1. Illustration of per-hand corrections in a single Tenhou game (7-dan net points $`+90, +45, 0, -135`$; a game selected as an extreme case in which the shown seat finished second). Entries report the seat's correction by category for each hand; the game's date, identifier and players and the hands' point transfers are omitted.*

| Hand | Deal | Dora indicator | Draws | Ura-dora | Hand total |
|---|---:|---:|---:|---:|---:|
| East 1 | −1.8 | 0.0 | −8.0 | 0.0 | −9.8 |
| East 1, 1 honba | −2.3 | −0.1 | +7.8 | 0.0 | +5.4 |
| East 2 (dealer) | +14.8 | +2.4 | −5.0 | −1.1 | +11.1 |
| East 3 | −1.4 | +1.0 | +1.7 | 0.0 | +1.3 |
| East 4 | −2.4 | −0.7 | +2.7 | 0.0 | −0.4 |
| South 1 | −2.5 | −0.5 | +2.6 | 0.0 | −0.4 |
| South 2 (dealer) | +10.2 | −1.8 | +0.6 | +0.1 | +9.2 |
| South 3 | +0.1 | −1.4 | +0.9 | 0.0 | −0.4 |
| South 4 | +4.3 | +2.6 | +129.1 | +122.9 | +259.0 |
| Game total (raw result +45, second place) | +18.8 | +1.6 | +132.5 | +122.0 | +275.0 |

Example 1 illustrates how the estimator decomposes luck within a single game. Entering South 4 in fourth place, the player drew their winning tile and hit one ura-dora to climb to second place; the estimator attributes $`+129`$ points to South 4 draws and $`+123`$ points to ura-dora, while assigning minimal corrections to the preceding eight hands. The seat's raw outcome of $`+45`$ adjusts to $`-230`$, and the four seats' corrections sum to zero: the third- and fourth-place seats receive corrections of $`-77`$ and $`-254`$ points, adjusting their scores from $`0`$ and $`-135`$ to $`+77`$ and $`+119`$. A single corrected result is not a verdict on a single game, since the decisions of that game also enter it; its meaning lies in the average over many games, whose noise it halves.

### 7.5 Pre-game unpredictability and skill preservation (C5)

*Table 12. Out-of-sample predictability of game-level corrections from pre-game information (Theorem 6, statement 1). Reported values are out-of-sample $`R^2`$ and account-clustered $`z`$-statistics of linear predictors. Feature sets: Tenhou development uses prior raw and corrected means, prior game count, dan and rating; Tenhou sealed (frozen script) uses the same features computed from earlier 2025 games only, omitting rating; Mahjong Soul uses development-period raw and corrected means, $`\log`$ game count and mean decision score for accounts with at least 50 prior games. On Tenhou, accounts are split into two halves and $`z`$ is the account-clustered improvement of the fitted predictor over the training mean on the held-out half (negative: worse than the mean); on Mahjong Soul, predictions are cross-fitted in ten folds of accounts and $`z`$ is the account-clustered covariance of prediction and correction. The null columns come from 200 permutations in which the accounts' features are exchanged among accounts, with the same split and algorithm as the observed value (a re-analysis after unsealing).*

| Dataset | Seats tested | $`R^2_{\text{oos}}`$ | $`z`$ (account-clustered) | Null of $`z`$: mean, central 95% | Two-sided $`p`$ of $`z`$ / of $`R^2`$ | Theorem 6 identities |
|---|---:|---:|---:|---|---|---|
| Tenhou 2023–2024 (development) | 667,911 | $`5 \times 10^{-6}`$ | +1.04 | −1.02; −3.01 to +0.94 | 0.05 / 0.03 | 8 statistics, all $`\lvert z \rvert \le 1.21`$ |
| Tenhou 2025, 7-dan points (sealed) | 269,898 | $`-4.2 \times 10^{-5}`$ | −1.77 | −0.83; −2.85 to +1.28 | 0.42 / 0.26 | 4 statistics in $`[-0.61, +1.64]`$ |
| Tenhou 2025, average rank (sealed) | 269,898 | $`-7.1 \times 10^{-5}`$ | −2.38 | −1.00; −3.00 to +1.13 | 0.17 / 0.03 | 4 statistics in $`[-0.78, +1.14]`$ |
| Throne 2026 (sealed) | 46,848 | $`-1.44 \times 10^{-4}`$ | −1.33 | −0.91; −4.15 to +1.87 | 0.79 / 0.97 | — |
| Jade Jan–Aug 2024 (development re-examination) | 992,271 | $`-3 \times 10^{-6}`$ | +0.34 | −0.39; −4.44 to +2.16 | 0.70 / 0.51 | — |

No tested pre-game feature set explained the luck corrections out of sample (Table 12): $`R^2_{\text{oos}}`$ never exceeded $`5 \times 10^{-6}`$, and all five $`z`$-statistics met the pre-registered criterion $`|z| < 2.5`$. That criterion assumed a standard normal statistic, which a re-analysis after unsealing showed to be wrong. A predictor with $`p`$ fitted coefficients is expected to do slightly worse than the mean out of sample, as is known for comparisons of nested forecasting models (Clark & West, 2007), so under the null hypothesis the Tenhou statistic is centred near $`-1`$ (analytically $`-\tfrac{1}{2}\sqrt{p\,n_{\text{test}}/n_{\text{train}}}`$) with standard deviation 1.0–1.1, and the Mahjong Soul statistic, whose clustered standard error ignores the coefficients shared within a fold, is centred between $`-0.4`$ and $`-0.9`$ with standard deviation 1.6; pure-noise data with the real account sizes give the same distributions, in which $`|z| \ge 2.5`$ occurs in 7%–10% and 12%–19% of null draws.

Judged against the permutation null instead, three of the ten observed values fall outside the central 95% range: $`z`$ and $`R^2`$ of the Tenhou development row lie above it ($`p = 0.05`$ and $`0.03`$, the direction of a predictor that works), and $`R^2`$ of the sealed average-rank row lies below it ($`p = 0.03`$, a predictor worse than chance). The single-split statistics also vary with the random split by about as much as the null distribution does (standard deviation 0.5–1.1 over 50 seeds; the registered seeds of the first and third rows sit at the 98th and 6th percentiles of that variation). When each statistic is averaged over 50 splits and referred to the same 200 permutations, all five rows lie inside the central 95% range of their null distributions for both statistics (two-sided $`p`$ of the averaged $`z`$: 0.25, 0.69, 0.40, 0.51 and 0.88 in the order of Table 12; of the averaged $`R^2`$: 0.36, 0.59, 0.38, 0.29 and 0.99). The three single-split exceedances therefore reflect the choice of split, and no row shows that the corrections can be predicted. The permutation reference exchanges feature histories between accounts whose records differ in length and in how they ended; it is an exact randomisation test only if those histories are exchangeable across accounts, and it is used here as a reference distribution.

In the post-unsealing Tenhou re-analysis following the full written plan (including 2023–2024 raw and corrected averages, game count, history indicator, pre-game dan and pre-game rating), $`R^2_{\text{oos}}`$ was $`-3.9 \times 10^{-5}`$ ($`z = -1.57`$, permutation $`p = 0.77`$) for 7-dan points and $`-6.9 \times 10^{-5}`$ ($`z = -2.46`$, permutation $`p = 0.18`$) for average rank; lowering the entry threshold from 60 to 50 games placed all eight Theorem 6 statistics between $`-0.61`$ and $`+1.31`$. In synthetic-account experiments, known mean differences between high-dan and low-dan mixtures were the same before and after correction ($`|z| \le 0.32`$ across three datasets), while random synthetic accounts achieved effective sample-size gains of 1.82–2.11×.

On sealed Jade data, broken seat linkage renders account-level predictors uninformative (Section 7.11): the pre-registered truncated outcome yielded $`R^2_{\text{oos}} = 1.3 \times 10^{-5}`$ ($`z = 4.96`$), and a re-analysis after unsealing with the reconstructed final score (Section 4.12) and its correction yielded $`R^2_{\text{oos}} = -5 \times 10^{-6}`$ ($`z = -4.06`$). Permuting account history features across accounts (20 replicates) showed the same departure from a standard normal null on these data, with the statistic averaging $`-1.5`$ (SD 1.8, range $`-6.4`$ to $`+0.8`$) for final scores and $`-0.8`$ (SD 1.5, range $`-4.8`$ to $`+2.1`$) for truncated scores, placing the observed final-score value inside its permutation range and the truncated-score value above it.

Statistical unpredictability tests have limited power against subtle leakage. In the resampling simulator, an artificial leak transferring fraction $`\lambda`$ of each account's true level into its correction reaches 80% detection power only around $`\lambda \approx 0.5`$ within a population as narrow as the Phoenix room. Assurance against small leaks therefore comes jointly from Theorem 1 and the implementation verifications of assumptions A4 and A6 (temporal separation, truncation invariance and cross-fitting audits), complemented by these empirical diagnostics for gross faults.

### 7.6 Interval coverage under stopping and on future games (C6)

![Figure 8](figures/fig08_stopping_coverage.png)

*Figure 8. Coverage of nominal 95% intervals at stopping time for corrected scores of synthetic accounts constructed from real games under realistic stopping rules, stratified by stopping reason. Simultaneous whole-record coverage of the anytime-valid sequences (not plotted) ranged from 97.8% to 99.9% in stopped groups. Data: [`results/paper/fig08_stopping_coverage.csv`](../results/paper/fig08_stopping_coverage.csv).*

Under result-dependent stopping, fixed-sample central-limit intervals centred on corrected account means achieved only 86.1%–91.9% coverage at stopping time for accounts stopping after losing streaks or upon reaching targets (84.2%–91.8% with raw scores). By contrast, anytime-valid confidence sequences covered 99.2%–100% at the stopping time (97.8%–99.9% simultaneously across all game counts), and the hierarchical posterior covered 95.4%–99.4% (Figure 8). Coverage above the nominal 95% means that the sequences are conservative: their intervals are wider than a fixed-sample interval, which is the price of validity at every stopping time, and the guarantee of the Gaussian-mixture sequence is asymptotic (Section 5.5). Sample averages exhibited substantial stopping bias (on Tenhou 7-dan points, $`-7.6`$ points following losing streaks and $`+6.3`$ points upon reaching targets); luck correction halved both biases ($`-3.8`$ and $`+3.2`$), consistent with halving single-game variance, while the hierarchical posterior remained nearly unbiased.

Selection similarly inflates the upper tail of rankings sorted by sample averages. In the resampling simulator with a true-level standard deviation of 0.02 rank units, the top 1% of accounts with at least 500 games ranked by raw average rank overstated their true strength by an average of 0.086 rank units (over four standard deviations of true skill); among accounts with at least 1,000 games the gap was 0.063. Ranking by luck-corrected averages narrowed this upward bias to 0.062 and 0.037 rank units, whereas ranking by the empirical Bayes posterior mean reduced it to at most 0.002 across every configuration. A list of raw averages therefore reports mostly luck at its top, and correction alone does not cure this; shrinkage does.

![Figure 9](figures/fig09_calibration.png)

*Figure 9. Calibration on future games. (a) Coverage of 80% and 95% prediction intervals for future account averages across the 16 Tenhou cells of the corrected posterior (2 metrics × 4 thresholds × 2 targets; the 16 raw-posterior cells also met their bands and are omitted) and the 6 Throne cells of the corrected record (3 horizons × 2 targets; the remaining three Throne models are omitted). (b) Predicted pairwise ordering probability versus observed accuracy, one point per cell (a metric, a referee and a threshold or horizon), for all pairs and for the nested subsets with predicted confidence at least 60% and 70%; cells with fewer than 500 sampled pairs are not drawn. Data: [`results/paper/fig09_calibration.csv`](../results/paper/fig09_calibration.csv).*

Prediction intervals for individual accounts maintained nominal coverage on future sealed games (Figure 9a). On Tenhou 2025, the corrected posterior achieved 77.5%–80.1% coverage at nominal 80% and 93.8%–95.8% at nominal 95% across all 16 cells, with all 32 pre-registered cells (raw and corrected) falling within their acceptance bands. On Throne 2026, all 6 corrected-record cells (76.5%–80.9% and 93.6%–97.4%) and all 24 cells across the four Throne models satisfied their bands, with calibration-slope intervals containing 1 in 15 of the 24 cells.

Pairwise ordering probabilities proved overconfident one year ahead (Figure 9b). Among Tenhou pairs with predicted confidence of at least 0.70, mean predicted confidence was 76.1%–77.3% against observed ordering accuracy of 69.4%–72.0% on raw 2025 outcomes (with 6 of 8 cells falling more than two standard errors below prediction). In the Throne Room, evaluated 13 months after development on the 417 accounts with at least 20 future games, predicted confidence of 74.7% exceeded observed accuracy of 64.2% under corrected referees (3,851 pairs; $`z = -2.52`$), and 73.1% exceeded 60.7% under raw referees (1,050 pairs; $`z = -1.27`$, the standard error of the difference being 9.8 percentage points). The two shortfalls, 10.5 and 12.4 percentage points, agree in size; the corrected referee measures it more precisely. The cells with a fixed number of future games rest on 115 to 251 accounts and 180 to 665 pairs and scatter widely (shortfalls of 12.9 to 37.3 percentage points). Calibration slopes mirrored this attenuation, spanning 0.73–0.87 on Tenhou across thresholds with at least 200 past games (with confidence intervals excluding 1 in 10 of 12 cells). The posterior model treats an account's level as constant between the estimation period and the next year; skill and the playing population change over a year, and the model contains no term for that change, nor for which accounts go on playing.

The intervals held while the pairwise confidences did not because the two respond differently to the same shortfall. A calibration slope $`b < 1`$ means that the difference between two accounts one year later is, on average, $`b`$ times the predicted one. For a single account this displaces the centre of the interval by $`(1 - b)`$ times the account's distance from the population mean, which is small beside the interval's width: that width is set mainly by the chance variation of the future games themselves (for 100 future games of raw 7-dan points, a variance of 71 squared points against a posterior variance below 5 in the cohort with at least 200 past games). Coverage accordingly stayed inside its bands, leaning below nominal (77.5%–80.1% and 93.8%–95.8%). Pairs with predicted confidence of at least 0.70 are the pairs with the largest predicted differences, where the factor $`b`$ acts in full: shrinking the predicted difference by the slope of each cell turns its predicted confidence $`p`$ into $`\Phi(b\,\Phi^{-1}(p))`$, which is 70.7%–73.5% across the eight Tenhou cells with raw targets, against predicted 76.1%–77.3% and observed 69.4%–72.0%. The slope thus accounts for 59%–89% of the shortfall, cell by cell.

In the Jade development-period re-examination, pairwise ordering against corrected referees fell within sampling variation (74.6% predicted versus 72.8% observed across 6,419 pairs, $`z = -1.51`$), while remaining overconfident against raw referees (73.4% versus 69.4%, $`z = -3.33`$). A re-analysis after unsealing, with the future noise estimated from 2023–2024 instead of 2025, left all 32 Tenhou coverage cells inside their bands (corrected posterior 77.5%–80.1% and 93.8%–95.6%) and changed the pairwise figures by at most 0.0004.

### 7.7 Out-of-time prediction and comparison with platform indicators (C7, C8)

*Table 13. Tenhou out-of-time prediction of 2025 outcomes from 2023–2024 records (7-dan net points; weighted mean squared error, lower is better). Columns 4–7 report bootstrap improvements (baseline error minus corrected-posterior error) with 95% intervals; bold marks intervals strictly above zero.*

| Threshold (past, future games) | Accounts | Corrected posterior | vs raw posterior | vs stable dan | vs end-2024 rating | vs end-2024 dan |
|---|---:|---:|---|---|---|---|
| (100, 50), raw target | 947 | 21.24 | +0.51 [−0.06, +1.09] | **+1.24 [+0.44, +2.02]** | **+1.30 [+0.44, +2.24]** | **+1.65 [+0.60, +2.60]** |
| (200, 100), raw target | 690 | 16.44 | +0.40 [−0.22, +1.00] | +0.80 [−0.04, +1.66] | +0.88 [−0.14, +1.84] | +0.87 [−0.20, +1.90] |
| (500, 100), raw target | 481 | 14.61 | +0.37 [−0.37, +1.04] | +0.72 [−0.31, +1.61] | **+1.31 [+0.10, +2.41]** | **+1.26 [+0.09, +2.43]** |
| (200, 100), corrected target | 690 | 9.59 | +0.46 [−0.003, +0.94] | **+0.68 [+0.02, +1.34]** | **+1.13 [+0.40, +1.87]** | **+0.92 [+0.20, +1.65]** |
| (500, 100), corrected target | 481 | 8.49 | +0.48 [−0.11, +1.01] | **+0.74 [+0.04, +1.33]** | **+1.53 [+0.68, +2.45]** | **+1.29 [+0.35, +2.14]** |

Across all eight pre-registered Tenhou cells (two metrics × four thresholds), the corrected hierarchical posterior achieved the lowest prediction error and highest correlation of the seven methods compared (Table 13 summarises the main 7-dan comparisons; the two methods it omits are the unshrunk raw and corrected averages). Under the pre-registered criterion requiring statistical significance against all four baselines on the two main thresholds using raw 2025 targets, 2 of 8 comparisons reached significance (against end-2024 rating and dan at the (500, 100) threshold), while the remaining 6 showed positive point gains whose 95% bootstrap intervals included zero. Evaluating against a single year of raw outcomes has limited statistical power because chance variance across 100 future games is roughly 35 times larger than the MSE reduction being detected. Evaluated against corrected 2025 targets, the corrected posterior outperformed stable dan, rating and dan in all 12 comparisons on the four thresholds.

Over a longer two-year development horizon (2021–2022 predicting 2023–2024 for 488 accounts with at least 500 past and 200 future games), MSE stood at 8.95 for the corrected posterior versus 9.81 (stable dan), 9.94 (rating), 10.18 (raw posterior) and 10.19 (dan). Anytime-valid confidence sequences narrowed by 28%–29% under luck correction (width ratios 0.707 for average rank and 0.717 for 7-dan points), and cohorts grouped by pre-2025 peak dan remained strictly ordered in 2025 under both raw and corrected outcomes (corrected average ranks of 2.536, 2.519, 2.494 and 2.473 for peak 7-dan, 8-dan, 9-dan and 10-dan or above).

*Table 14. Mahjong Soul out-of-time prediction (weighted mean squared error of per-game scores). The final two columns give bootstrap error reductions (baseline minus method) with 95% intervals; bold marks intervals strictly above zero. Jade uses final scores with reconstructed last hands (Section 4.12); all predictors share the same additive reconstruction residual variance.*

| | Accounts | Raw posterior | Corrected record (part 1) | + decision score | Next level (part 3) | Part 1 over raw posterior | Part 3 over part 1 |
|---|---:|---:|---:|---:|---:|---|---|
| Throne 2026, raw target (blind) | 417 | 300.57 | 296.60 | 300.71 | 299.49 | +3.98 [−0.81, +8.94] | −2.90 [−8.18, +2.02] |
| Throne 2026, corrected target (blind) | 417 | 153.71 | 149.61 | 151.70 | 150.01 | **+4.10 [+0.31, +7.95]** | −0.40 [−4.56, +3.48] |
| Jade Jan–Aug 2024, raw target (development) | 14,692 | 309.78 | 308.38 | 300.07 | 296.54 | **+1.40 [+0.55, +2.24]** | **+11.84 [+9.87, +13.82]** |

In the Throne Room blind test, the corrected record significantly outperformed the raw posterior against corrected 2026 targets and showed an improvement of the same sign but with an interval containing zero against raw targets (Table 14). Neither model-based extension improved upon the corrected record across the 13-month gap. In the Jade development-period re-examination, however, the full model-augmented estimate improved strongly, raising weighted correlation with future results from 0.107 (raw) and 0.130 (corrected record) to 0.217.

![Figure 10](figures/fig10_fictional_league.png)

*Figure 10. Simulated league with known true levels: Spearman rank correlation between each estimator and ground truth for players with at least 200, 500 and 1,000 games. Data: [`results/paper/fig10_fictional_league.csv`](../results/paper/fig10_fictional_league.csv).*

In the simulated league with known ground truth, current dan correlated poorly with true skill even among players with at least 1,000 games (Spearman $`\rho = 0.437`$); stable dan (0.696) and raw averages (0.716) performed similarly, whereas corrected averages (0.804) and the corrected hierarchical posterior (0.811) ranked highest (Figure 10). Overlap between the estimated top 50 and true top 50 rose from 36% for current dan and 50% for stable dan to 70% for the corrected posterior, whose nominal 95% intervals achieved 94.9% coverage. Because this benchmark relies on simulated players and an assumed 45% variance reduction, it illustrates the performance attainable when model assumptions hold exactly.

### 7.8 Sample-size resolution

*Table 15. Estimation precision at 1,000 complete games within the population of accounts reaching that length (Jade: a hypothetical complete record of 1,000 games, of which the archive holds about 130 at sampling rate 0.13; final scores with reconstructed last hands as in Section 4.12). Posterior SD is in rank points per game.*

| Room | Information source | Reliability $`R`$ | Average pairwise confidence | Pairs ≥ 95% confident | Posterior SD |
|---|---|---:|---:|---:|---:|
| Throne | Raw record | 0.376 | 71.0% | 3.4% | 2.96 |
| Throne | Corrected record | 0.538 | 76.2% | 12.8% | 2.55 |
| Throne | + decision score | 0.690 | 81.2% | 27.0% | 2.09 |
| Throne | + composite $`S`$ | 0.755 | 83.5% | 34.9% | 1.86 |
| Jade | Raw record | 0.594 | 78.0% | 17.4% | 3.20 |
| Jade | Corrected, old-format logs | 0.710 | 81.9% | 29.3% | 2.71 |
| Jade | Corrected, complete information | 0.730 | 82.6% | 31.8% | 2.61 |
| Jade | Corrected (complete) + decision score | 0.858 | 87.7% | 50.3% | 1.90 |
| Jade | Corrected (complete) + composite $`S`$ | 0.885 | 89.0% | 55.4% | 1.70 |

![Figure 11](figures/fig11_resolution.png)

*Figure 11. Average pairwise ordering confidence between two random accounts of a given record length (development period; decision-layer curves use forward-looking development estimates). Data: [`results/paper/fig11_resolution.csv`](../results/paper/fig11_resolution.csv).*

Figure 11 and Table 15 quantify how reliably two accounts of equal record length can be ordered. The true spread of levels is narrow: among 1,000-game Throne accounts, the standard deviation of true levels is 3.7 rank points per game against 110 for a single corrected game; among Tenhou accounts with at least 1,000 games, the corrected-scale standard deviation of true average rank is 0.023 rank units. Two structural patterns stand out in Figure 11. First, the raw and corrected curves rise gradually because accounts reaching longer records form an increasingly homogeneous cohort ($`V(n)`$ decreases with $`n`$). Second, curves incorporating decision information are flat or even fall at short records: the decision score contributes information roughly proportional to prior precision (approximately one prior precision unit in the Throne Room and three in the Jade Room, equivalent at 1,000 games to roughly 910 additional corrected games in the Throne Room and 1,220 complete-log corrected games in the Jade Room); it dominates when the record is short, and as records lengthen the population narrows about as fast as the record's own weight grows.

The Jade rows of Table 15 describe an account whose complete record of 1,000 games is available and corrected. The archive holds about 130 of those games. Computed from the 130 sampled games alone, with the same $`V`$ and the same within-account variances, reliability is 0.160 for the raw record and 0.242 for the record corrected from old-format logs, and average pairwise confidence is 63.1% and 66.4%, against 78.0% and 81.9% for the complete record. The complete-record rows state what the method would deliver on a full Jade history; the sampled-record figures state what the present archive supports.

![Figure 12](figures/fig12_fixed_population.png)

*Figure 12. Games required per player to achieve a target average pairwise confidence in a fixed population (Corollary 1), taking $`V`$ from the 1,000-game cohort. Markers indicate 80%, 85%, 90% and 95%. Data: [`results/paper/fig12_fixed_population.csv`](../results/paper/fig12_fixed_population.csv).*

*Table 16. Games required per player in a fixed population (Corollary 1), rounded up to the nearest integer reaching each confidence target. Jade uses final scores with reconstructed last hands (Section 4.12); the final column applies the within-account variance of complete-log corrected scores.*

| Target average confidence | Throne raw | Throne corrected | Jade raw | Jade corrected (old-format logs) | Jade corrected (complete logs) |
|---|---:|---:|---:|---:|---:|
| 80% | 3,144 | 1,626 | 1,295 | 774 | 700 |
| 85% | 6,393 | 3,306 | 2,634 | 1,573 | 1,422 |
| 90% | 15,720 | 8,130 | 6,475 | 3,868 | 3,497 |
| 95% | 66,158 | 34,212 | 27,250 | 16,276 | 14,714 |
| Reduction factor | — | 1.93× | — | 1.67× | 1.85× |

Within a fixed population, Corollary 1 gives the sample-size savings in closed form under the model of Section 5.3 (Figure 12, Table 16): luck correction reduces the games required for any precision target by a factor of 1.93 in the Throne Room, and in the Jade Room by 1.67 with old-format logs and 1.85 with complete logs. On identical complete-log games, restricting to old-format information leaves within-account variance 1.13 times that of complete-log correction (10,526 versus 9,333), reflecting the uncorrectable post-kan nodes and non-final-hand ura-dora (under the earlier truncated-score outcome, old-format logs saved a factor of 1.60). The same calculation for Tenhou's Phoenix room, taking the 421 accounts with at least 1,000 games in 2023–2024 (true-level standard deviation 0.0227 rank units; within-account variance of a game's rank 1.243 raw and 0.621 corrected), gives about 4,580 raw and 2,290 corrected games per player for 80% average confidence and about 96,400 and 48,100 for 95%, a reduction factor of 2.00. Equal confidence for all pairs is not attainable from results alone at realistic record lengths: 95% average confidence needs tens of thousands of games even after correction. The average over all pairs also hides how slowly close pairs separate: for two Phoenix-room accounts whose true average ranks differ by 0.02 (about one standard deviation of true level), the account with the better average over 1,000 games each is the stronger one with probability 65.6% on raw results and 71.5% on corrected results.

### 7.9 The decision layer

![Figure 13](figures/fig13_decision_layer.png)

*Figure 13. Throne Room (development period): forward-looking predictable variance of future corrected scores for predictors computed from each account's first 200, 500 or 1,000 games, with 95% bootstrap intervals. Data: [`results/paper/fig13_decision_layer.csv`](../results/paper/fig13_decision_layer.csv).*

*Table 17. Share of true between-account variance captured by each predictor in the Throne Room (forward-looking development design, adopted discard-only specification matching Figure 13). Decision categories are the per-decision advantages averaged separately within 12 classes of discard decision (defined by the player's shanten, by whether the player has called and by whether an opponent has declared riichi) and combined by ridge regression; agreement is the mean log-probability of the chosen action under the policy head together with the mean value gap to the highest-valued action; the 132 style ratios are ratios of seat-level event counts, a larger set than the 26 style statistics of the composite score (Section 5.7). Shares divide predictable variance by true-level variance (23.9, 16.4 and 14.4 points² at 200, 500 and 1,000 games), inferred from the corrected record's predictable variance and within-account variance.*

| Predictor | First 200 games (3,289 accounts) | First 500 games (1,348 accounts) | First 1,000 games (555 accounts) |
|---|---:|---:|---:|
| Raw record | 11% | 20% | 32% |
| Corrected record | 28% | 40% | 54% |
| Decision score (scalar) | 56% | 49% | 37% |
| Decision categories, agreement and corrected record | 65% | 69% | 65% |
| Full feature set including 132 style ratios | 73% | 72% | 74% |

Under the forward-looking evaluation design of Section 5.7, the corrected record captures 28% of true between-account variance after 200 games and 54% after 1,000 games (Figure 13, Table 17). The scalar decision score alone captures 56% at 200 games but declines to 37% at 1,000 games; combining decision categories, policy agreement and the corrected record reaches 65%–69%, and incorporating 132 style ratios raises the share to 72%–74%.

The decision score exhibits high internal reliability (odd–even game correlations of 0.90 at 200 games and 0.96 at 1,000 games), so its limit is validity, not noise: its long-run correlation with true level is 0.77 for accounts with short records and 0.61 for accounts with long ones. Nevertheless, it continues to discriminate among strong players: within the top third of accounts ranked by corrected record, the upper half by decision score outperformed the lower half in subsequent play by 4.4 points per game at 200 games (95% interval 3.5–5.4) and 3.4 points per game at 1,000 games (2.1–4.7).

In the Jade Room (up to 19 August 2024, evaluated against subsequent corrected final scores), the decision score over 100 sampled games captured 59%–66% of the estimated true-level variance versus 14%–18% for the corrected record (60%–71% versus 8%–11% against raw final scores), and Jade decision scores from at most 200 sampled games captured 40%–49% of the estimated true-level variance of the same accounts' corrected Throne Room results.

Doubling the number of training positions (from 22.2 to 44.5 million; the added positions all come from old-format Jade games, the Throne and new-format Jade samples being unchanged, and the distinct games drawn on rise from 2.01 to 2.05 million, 99.9% of those available) raised the captured share by 3 to 4.5 percentage points (55.9% to 59.0% at 200 games; ratio 1.055, 95% interval 1.003–1.110) with diminishing returns, while enlarging the network (width 256, six layers, 6.5 million parameters) offered no improvement (ratio 0.973, 0.910–1.037).

The score's errors also depend on style: partitioning Jade accounts into 20 groups by first-100-game style statistics kept every group within 1 point per game of predicted future corrected scores, yet 6 of 20 deviations exceeded $`|z| = 2`$, with the highest-riichi-rate cohort falling 0.59 points below prediction ($`z = -3.2`$) and the top 5% by calling frequency falling short by 0.95 points (95% interval 0.21–1.77).

All of these decision-layer gains were observed during development. In the sole clean blind test (Throne 2026; Table 14), neither the decision score nor the next-level regression outperformed the corrected record 13 months ahead. The decision layer is therefore reported as a calibrated predictor whose gains at short records are established on development data and not yet confirmed in a blind test. Because decision advantages are learned from observational play and continuation outcomes, they measure how strongly an account's choices predict its results under existing play, whereas causal claims regarding counterfactual action gains would require controlled experiments against fixed-strength agents.

### 7.10 Boundaries and structural limits (C9)

![Figure 14](figures/fig14_dan_boundary.png)

*Figure 14. Within-account change in luck-corrected fourth-place rate between dan levels (higher dan minus lower dan), comparing all games at each level with the games that remain once the first and last 10 games of every run of consecutive games at one dan level are removed (a run also ends where an account's record in the data window begins or ends). Tenhou 2021–2025, accounts with at least 50 games at each level (after trimming: 1,654 of 1,778 accounts for 7-dan vs 8-dan; 467 of 499 for 7-dan vs 9-dan). Data: [`results/paper/fig14_dan_boundary.csv`](../results/paper/fig14_dan_boundary.csv).*

A naive within-account comparison across dan ranks gives a luck-corrected fourth-place rate $`+0.55`$ percentage points higher at 8-dan than at 7-dan ($`z = 7.8`$; 1,778 accounts with at least 50 games at each level). The comparison sets an account's average over all its games at one level against its average at the other, weighted by its games at both; it does not follow individual promotions. The difference depends on the ends of dan periods. When the first and last 10 games of every run of consecutive games at one level are removed and accounts are again required to keep 50 games at each level (1,654 accounts), it falls to $`+0.02`$ percentage points ($`z = 0.3`$; Figure 14). A stopping artefact would produce this: promotions come at the end of lucky streaks and demotions at the end of unlucky ones, so the games next to a transition are selected on their results. The analysis does not isolate that mechanism, because trimming also removes the first and last games of each account's record in the window, where no transition took place, and the accounts and their weights change with it. Of the six pairs of dan levels compared after trimming, one differs significantly: an account's fourth-place rate is 0.36 percentage points lower at 9-dan than at 7-dan (467 accounts; $`z = -3.1`$; $`p = 0.012`$ after Bonferroni adjustment for six comparisons), consistent with stronger fourth-place avoidance under steeper penalties. The other four are 8-dan to 9-dan $`+0.02`$ ($`z = 0.2`$), 9-dan to 10-dan $`+0.44`$ ($`z = 1.7`$), 7-dan to 10-dan $`-0.45`$ ($`z = -1.5`$) and 8-dan to 10-dan $`-0.23`$ ($`z = -0.9`$), the last three on 79 to 101 accounts each. The six comparisons use different accounts and weights, so their differences need not add up along the ladder. Trimming removes the games next to a transition, not all selection: a segment that ends in promotion is selected towards good results over its whole length, and one that ends in demotion towards poor results. Because players also evolve over time and encounter changing opponent pools across dan levels, these within-account associations do not isolate causality on their own. Companion play statistics shift in parallel: moving from 7-dan, 8-dan or 9-dan to 10-dan coincides with a 0.40–0.53 percentage-point reduction in win rate ($`z`$ from $`-2.8`$ to $`-4.6`$) and a 0.49–0.69 percentage-point drop in calling rate.

*Table 18. Rank-order agreement and reversals across scoring rules (Tenhou 2021–2025, 969 accounts with at least 1,000 games; 468,996 pairs). Reversals denote pairs ordered with at least 70% confidence under the first rule that reverse direction under the second.*

| Rules compared | Spearman $`\rho`$ | Reversals among confident pairs |
|---|---:|---:|
| 7-dan points vs 10-dan points | 0.997 | 0.00% |
| Average rank vs 7-dan points | 0.938 | 3.08% |
| Average rank vs 10-dan points | 0.908 | 5.28% |

The ranking of strong players depends on the scoring rule (Table 18). Between average rank and 10-dan net points, 5.28% of pairs ordered with at least 70% confidence under average rank reverse ordering under 10-dan points, and 0.84% of all pairs attain at least 70% confidence in opposite directions under the two rules. Between the two fourth-place-penalising rules (7-dan and 10-dan), no confident pair reverses. Across all pairs, one account's estimated placement distribution (the four placement rates shrunk separately and renormalised) exhibits first-order stochastic dominance over the other in 55.7% of comparisons; for those pairs the ordering is the same under every monotone rule when each rule's score is computed from that one placement distribution (the scores of Table 18, shrunk rule by rule, are not bound by this). Specifying the scoring rule explicitly is therefore an essential part of the estimand (Section 5.1).

Dan cohorts also overlap substantially. Among accounts with at least 500 games, a randomly chosen account peaking at 9-dan holds a higher empirical Bayes estimate than a randomly chosen account reaching 10-dan or Tenhou-i in 22.2% of pairs, and 12.8% of peak-9-dan accounts exceed the median estimate of the 10-dan cohort; the corresponding pair-overlap shares are 5.5% for peak-8-dan accounts and 2.0% for accounts remaining at 7-dan. These shares compare estimates of long-run level; they are neither head-to-head results nor posterior probabilities for a given pair.

### 7.11 Seat-linkage defect in the Jade Room records

![Figure 15](figures/fig15_jade_linkage_break.png)

*Figure 15. Jade Room (2024): weekly proportion of seats occupied by accounts first observed prior to 2022, plotted separately by seat index. Properly linked data exhibit seat exchangeability. Data: [`results/paper/jade_seat_linkage_weekly.csv`](../results/paper/jade_seat_linkage_weekly.csv).*

During the sealed Jade evaluation, all account-level correlations collapsed to zero (including the correlation between an account's past raw average and future raw average, $`-0.003`$), even though game-level metrics remained normal (variance ratio 0.6203). Investigation traced the collapse to a defect in the records: beginning on 20 August 2024, player nicknames ceased to align with seat positions. Prior to that date, long-established accounts appeared uniformly across all four seats (seat-3 to seat-0 ratio between 0.995 and 1.007 from January to August 2024); immediately afterwards, the ratio dropped to 0.68 and stabilised near 0.56 (Figure 15). Likewise, an account's 2023 average correlated $`+0.075`$ with subsequent results before the break, falling to $`+0.005`$ (95% interval $`-0.024`$ to $`+0.037`$) afterwards. In 2025, an account's playing-style statistics correlated equally weakly across all four seat offsets (0.26–0.29 each), compared with 0.60 at the matching seat prior to the break.

The records give no way to restore the linkage, and the mechanism is not a plain random reshuffle, since seat 3 is affected differently from the other three. All account-level Jade analyses were consequently restricted to games through 19 August 2024, whereas game-level statistics, which do not rely on account identity, remain valid across all years. In addition, this defect had contaminated the final 15% of the Jade development corpus, inducing a spurious "recent change" signal (drift variance 6.89, 95% interval 1.29–14.69, falling to 4.31, 95% interval 0–12.58, after truncation). Development-stage checks had overlooked the break because neither seat exchangeability nor longitudinal account persistence had been included among ingestion checks.

### 7.12 Robustness audits

Following the blind tests, five additional diagnostic questions outside the pre-registered protocols were examined on the development corpus (Table 19).

*Table 19. Post-blind robustness checks conducted on development data.*

| Diagnostic question | Finding |
|---|---|
| Effect of adjusting for opponent strength (Throne) | At the game level, opponents' mean level enters with coefficient $`-0.966`$ (95% interval $`-0.981`$ to $`-0.949`$), yet the between-account SD of mean opponent strength is only 0.23–0.45 points (0.4%–0.6% of true variance). Adjusted and unadjusted rankings correlate 0.998, and 1.6% of accounts with at least 1,000 games move by more than 1 point. |
| Randomness of Jade game sampling | Counts of frequently sampled accounts per game match the binomial distribution implied by independent seats across all frequency thresholds (deviations below 1 percentage point), so the sample shows no sign of having been collected around particular accounts. The check cannot establish how the sample was drawn; sampling that depended on the time of day or on the outcome of a game would pass it. |
| Duplicate seat occupancy | An identical account occupies two seats in the same game in 0 of 760,061 Throne games and 1 of 1,960,469 Jade games. |
| Calibration in the upper tail (Throne) | At 200, 500 and 1,000 games, estimates for the top 5% of accounts (117, 53 and 24 accounts) agree with future outcomes within one to two standard errors, as do those for the top 20 of the 162 accounts with 2,000 games (the top 12%); within the top quintile, predicted pairwise confidence was 53%–55% and observed accuracy 51%–62%. |
| Equivalence of record average and current strength | In the Throne Room, first- and second-half record averages match closely ($`-8.07`$ vs $`-7.92`$ points). In the Jade Room, corrected scores improve along records (second half minus first half $`+1.9`$ to $`+2.9`$ points over roughly 520–860 days across qualifying accounts, SE 0.16–0.32), causing the next 25 sampled games to exceed the record-only estimate by 1.5 to 2.1 points; the next-level regression corrects this offset without bias. |

---

## 8 Discussion

### 8.1 Relation to prior work and empirical findings

Table 20 positions each methodological contribution alongside the closest existing work.

*Table 20. Methodological contributions compared with the closest prior work.*

| Aspect | Closest prior work | This work |
|---|---|---|
| Chance events covered | Draws, resampled deals and ura-dora via a reward predictor (Ogami et al., 2024) | All six event types under exact conditional laws: exact averaging over the 24 seat assignments of dealt hands (holding hand composition fixed), kan-dora and replacement draws ordered by the timeline rule, and exact ura-dora enumeration with hand-value recomputation (old-format logs omit post-kan nodes and earlier-hand ura-dora) |
| Estimand | Average rank | Full placement distribution, average rank and room-specific rank-point rules across three rooms, including Mahjong Soul's score term |
| Theoretical guarantees | Unbiasedness of the MIVAT formulation (Burch et al., 2018; White & Bowling, 2009) | Unbiasedness proven specifically for riichi mahjong via tile-exchangeability lemmas; exact variance identity; structural zero sums; training-objective theorem with counterexample; timeline and predictable-inclusion rules; account-level martingale identities; closed-form pairwise confidence and sample-size relations |
| Verification of skill preservation | Equivalence test with 0.06 rank-unit tolerance across 49 long-tenured survivors | Exact criterion (Theorem 6, statement 1) tested via out-of-sample pre-game unpredictability across five datasets (46,848 to 992,271 seats), alongside synthetic accounts of known composition |
| Account-level inference | Sample averages per player | Length-indexed empirical Bayes posterior (checked on future games); anytime-valid confidence sequences; corrected referee and forward-looking design against survivorship |
| Empirical validation | Held-out players from the same period | Exhaustive toy game, planted errors, complete seed-based wall reconstruction, and blind tests on future sealed data across two platforms with internally frozen plans and code, with failures and errors reported |
| Incomplete logs | — | Old-format logs made usable through predictable inclusion and conditional reconstruction of final scores from recorded actions |

Five findings are new as empirical facts:

1. **Magnitude and composition of removable chance:** luck correction removes approximately half of single-game score variance across both platforms, with live-wall and replacement draws accounting for roughly nine tenths (89.4%) of the variance of the total correction.
2. **Dan level and fourth-place rate:** the higher fourth-place rate that accounts show at 8-dan than at 7-dan depends on the first and last games of each dan period and is close to zero without them, whereas within-account fourth-place rates are lower at 9-dan than at 7-dan.
3. **Rule sensitivity of top rankings:** shifting from average rank to a rule with steep fourth-place penalties (10-dan net points) reverses the estimated ordering of roughly 5% of confident pairs of strong players (0.84% of all pairs are ordered with at least 70% confidence in opposite directions under the two rules).
4. **End-of-game selection on hidden indicators:** because large hands are disproportionately likely to end a game, the kan-dora and ura-dora han of final-hand winners in the Throne Room are predicted at 0.185 when game termination is ignored and observed at 0.237; conditioning on game termination closes this discrepancy (Section 4.12).
5. **Behavioural response to kan-dora reveals:** revealed kan-dora indicators measurably shift winning hand composition, with non-riichi winners in the Throne Room holding 6% more of the new dora than predicted by a uniform draw and winners whose riichi preceded the reveal holding 4% fewer (Table 5).

### 8.2 Limitations of existing evaluation methods

Outcome-based ranking systems retain full game-level luck and inherit stopping and selection biases; in our simulated league with known ground truth, current dan correlated at only 0.44 (Spearman) with true playing strength even among players with at least 1,000 games. Evaluations based on agreement with an AI agent measure similarity to that agent, and error rates failed to track average rank within Tenhou's Phoenix room (Ogami, 2025). Duplicate formats eliminate wall randomness experimentally by controlling deals prior to play, so they cannot be applied retrospectively to archival records. Extending variance reduction to human opponents' decision nodes under an assumed policy (the step responsible for AIVAT's largest gains) introduces bias; in our toy game, misspecified opponent corrections simultaneously lowered variance and created systematic bias (Table 8), an error invisible to variance-only evaluation. Similarly, granting a draw network access to the next tile lowered the variance ratio from 0.561 to 0.506 while invalidating unbiasedness. Variance reduction on its own therefore provides no assurance of validity, while equivalence tests conducted on long-tenured players suffer from both low statistical power and survivorship selection. Confidence in the present estimator rests on the combination of a proof that holds for every strategy and every value function, checks of each assumption of the proof, and tests on data that were sealed while the method was built.

### 8.3 Engineering

The complete pipeline ran on a single desktop workstation equipped with an Intel Core i7-10700KF processor (16 logical cores), 21 GiB of RAM allocated to the Linux subsystem, and one NVIDIA GeForce RTX 2070 SUPER GPU (8 GB VRAM). Constructing the feature cache across all 2.46 billion Tenhou events (2009–2024) required 35 minutes (roughly 1.16 million events per second). Seed-based reconstruction and verification of one year of walls (184,424 games, 1.95 million hands) completed in 35 seconds on a single process, and the draw network evaluated 60,000 games (29.7 million draw nodes, each computing an exact expectation over 37 tile kinds) in 105 seconds (about 3.5 microseconds per node). The Tenhou value-function ablation behind Table 10 and Figure 6 (spanning all model levels, the learning curve and the planted-leak networks) consumed 5.1 wall-clock GPU hours (7.8 process-hours across concurrent runs), with the primary draw network training in 61 minutes on 37.3 million states. Old-format Jade corrections required 2.7 GPU-hours, and the decision-layer learning-curve study required 7.4 GPU-hours.

Reproducibility was integrated throughout the workflow. Every result table is produced by a script from the underlying data, with fixed random seeds, and a single script draws all paper figures while saving plotted arrays alongside them. The test suite contains 1,475 automated tests, including exhaustive toy-game checks; on the analysis machine in its final state, 1,232 pass, while the remaining 243 require replay caches, feature files or raw archives that were removed or archived to free disk space and halt cleanly naming the missing file (237 skipped, 6 failed). The public repository contains the 498 of these tests that need no game records, and all of them pass. Sealed evaluations executed against frozen SHA-256 manifests, and training-set audits confirmed that no value function evaluated any game used in its own training. Once computed, the per-game correction tables form a reusable resource that downstream studies of strategy or AI performance can drop in directly without retraining.

### 8.4 Limitations

1. **Ceiling of chance-only correction.** Because variation generated by opponents' decisions remains untouched, the current value functions approximately halve required sample sizes; Theorem 3 defines the theoretical ceiling of correction at the chance nodes of Table 3, which we have not estimated; the composition of the four dealt hands is not among those nodes and stays in the corrected score (Section 4.3). Attaining 95% average pairwise confidence across all pairs remains infeasible at realistic human record lengths (Table 16).
2. **Temporal drift.** The account-level posterior assumes constant skill over time. One year ahead, pairs predicted with at least 70% confidence were ordered accurately 4 to 7 percentage points less often than predicted on Tenhou and 10.5 (corrected referees) and 12.4 (raw referees) percentage points less often in the Throne Room, with Tenhou calibration slopes of 0.73–0.87. In the Jade Room, corrected scores rise along records (improvement, the retention of improving players and changes in opposition are not separated), so record-wide averages understate the current level by roughly 2 rank points; the next-level regression corrects for this trend.
3. **Jade Room data constraints.** The Jade archive constitutes a 13% sample compromised by seat-linkage errors after 19 August 2024, and how the sample was drawn is not documented. Complete-record Jade figures rely on sample-to-complete conversions untested on complete Jade histories, and they describe a record that the archive does not hold: on the sampled games alone, average pairwise confidence at 130 games is 66.4%, against 81.9% for the 1,000 complete games they represent (Section 7.8). Old-format final hands require score reconstruction incorporating a kan-dora tilt estimated on complete logs (on complete-log Jade games, which date from 2019 and 2020 whereas most old-format records are later, predicted final-hand kan-dora and ura-dora han lie 0.007 below actual values, $`z = 2.8`$); the tilt is common to all players of a room, and the reconstruction error of players who respond differently has not been measured at account level. Old-format corrections omit post-kan nodes and non-final-hand ura-dora.
4. **Decision-layer limitations.** Both the decision score and composite score $`S`$ are population-calibrated predictors. The decision score's long-run correlation with true strength lies between 0.61 and 0.77, atypical playing styles may be under- or over-rated, and short-record gains observed in development remain unconfirmed in blind testing.
5. **Estimand and prior simplifications.** Every account is evaluated under a fixed reference rank despite rank-dependent fourth-place penalties; in particular, the Throne Room mixes Saint players facing heavy fourth-place penalties with Celestial players who do not (the two scoring rules correlate 0.94 across accounts). Indexing the population prior by record length reuses outcome-correlated length information under result-dependent stopping (Section 5.5), so its calibration rests on the tests on future games, not on Theorem 6. The account-level model also takes true levels as normally distributed, uses a common within-account variance on Mahjong Soul (a shrunk account-specific one on Tenhou), treats estimated population parameters as known, and treats the records of two accounts as independent, omitting the covariance of games played at the same table (Section 5.4); these simplifications are checked only through the coverage and calibration tests on future games.
6. **Account identity.** Accounts are defined strictly by player names or nicknames; renamed accounts are split and shared or transferred accounts are merged, without any mechanism to detect either.
7. **Statistical power against platform indicators.** On Tenhou, pre-registered superiority over dan, rating and stable dan reached significance in 2 of 6 primary comparisons (and in 0 of 2 against the raw posterior). Because Mahjong Soul logs omit player ranks, platform-indicator comparisons exist only for Tenhou and in simulation.
8. **Power of skill-absorption diagnostics.** Empirical pre-game unpredictability checks detect large leaks only; protection against subtle leakage depends on Theorem 1 combined with structural implementation checks. The registered criterion $`|z| < 2.5`$ treated the clustered statistic as standard normal, whereas under the null hypothesis it is centred below zero and, on Mahjong Soul, wider (Section 7.5); the permutation reference was added after unsealing.
9. **Exhaustion of sealed data.** Both sealed evaluation windows have now been opened; subsequent blind evaluations will require newly collected games.
10. **Operational process.** Interface bugs in both platforms' frozen evaluation scripts surfaced only upon unsealing and could have been caught via a dry run on a mock-sealed year. Similarly, the Jade seat-linkage defect escaped development checks because seat exchangeability and longitudinal persistence were omitted from ingestion validation. Raw source archives were moved to external backup storage after analysis; upstream stages remain repeatable after restoration, with source checksums preserved.
11. **Implementation errors identified in cross-review.** Following unsealing, a review directed by the author with an AI tool that had written none of the code (see Use of AI tools) found three implementation errors in the Mahjong Soul pipeline alongside several overstated claims in the initial draft: (a) omitting centring on the score term of the seat-order correction in the sealed Throne script (a uniform constant offset; Section 7.3); (b) inferring the converter regime from tiles across all hands of a game; and (c) deal weights exact only under certain red-five versus plain-five tie-breaking rules. Error (a) was resolved via post-unsealing re-analysis. Errors (b) and (c) were fixed in code, unit-tested and quantified after restoring raw archives. In development, 23 Throne games shifted regime, 552 switch-day games were dropped, and red-five ties affected 2,285 Throne, 294 complete-log Jade and 16,190 old-format Jade games; every variance ratio shifted by at most $`6.4 \times 10^{-5}`$ and every within-account variance by at most 0.025%, leaving all reported figures unchanged at displayed precision. On sealed data, regenerating old-format Jade tables with frozen code reproduced the reported ratios 0.6203 and 0.6204, applying the red-five rule (6,625 and 569 games) left both unchanged to four decimal places, and removing the 2 misclassified sealed Throne games altered no reported figure. Separately, the old-format Jade outcome was changed from the truncated score to the reconstructed final score (Section 4.12).
12. **Internal registration.** Analysis plans and SHA-256 manifests were stored within project files rather than deposited in an independent public registry, and the Mahjong Soul plan file was later edited in place; no third party holds a time-stamped copy, and readers must rely on the project's records for the order of events. Future blind evaluations should archive frozen digests with a third-party time-stamped registry prior to unsealing.
13. **Games and accounts selected after the fact.** Theorem 1 holds over all games, not over a subset chosen by what happened in a game. Three exclusions are of this kind: games with replay-engine errors (301 of 3.07 million Mahjong Soul development games and 4 of 23,182 sealed Throne games), one internally inconsistent Tenhou game, and the 667 old-format games whose final hand could not be reconstructed (0.03%; Section 4.12). If the corrections of the excluded games are of ordinary size (a standard deviation of the order of 100 rank points per game), the mean correction of the retained games shifts by about the exclusion rate times that size, some 0.03 points per game; this has not been measured. Likewise, the out-of-time tests require a minimum number of games in the future period, so their calibration and prediction results describe accounts that kept playing.

### 8.5 Applications and future directions

**Players** can obtain strength estimates accompanied by uncertainty intervals whose coverage was tested on future games, a decomposition of past variance attributable to chance, and tests of longitudinal skill change directly from their own records. **Tournament and league organisers** can combine corrected outcomes with the fixed-population resolution tables when choosing qualification lengths; the tables give the confidence averaged over pairs of a fixed population, not the probability that a whole ranking or qualification list is correct, and a format with its own pairing or shared walls needs its own variance calculation (Section 5.4). **Platform operators** can deploy the chance-node calibration of Section 7.2 for routine shuffle monitoring; the procedure identified a converter artefact in Mahjong Soul logs while finding Tenhou's walls consistent with uniform shuffling over 24.8 million hands, and it can flag random-number-generator anomalies large enough to manifest in stratified residuals. **AI evaluation** gains an approximate halving of required match counts for equal precision, and because Theorem 1 holds game by game, chance-node corrections can be applied directly within duplicate match formats, where the covariance between paired games enters the variance. **Strategy researchers** can substitute luck-corrected scores as lower-noise outcome variables, as illustrated by the fourth-place-avoidance analysis in Section 7.10.

Three natural extensions follow directly from the limitations above. First, the draw learning curve shows continuing gains with additional training data, indicating room for further variance reduction. Second, dynamic hierarchical models permitting latent playing strength to drift over time should mitigate one-year pairwise overconfidence. Third, evaluating the estimator on matches among agents of known relative strength across shared walls would provide a direct ground-truth check of unbiasedness alongside the mathematical proof. The underlying methodology extends to three-player riichi mahjong and other games whose chance events have exactly known conditional laws, provided that chance nodes, deal permutations (6 for three players), tile sets, special draws and scoring rules are formulated and validated for each rule set.

A measurement that can rank players also raises questions about publication. We publish no individual's estimate or rank. The tools produce aggregate output by default, and the method is described so that anyone can reproduce it on records they are entitled to use.

---

## 9 Conclusion

Playing strength in riichi mahjong can be estimated directly from archival game records using a chance-node control variate whose unbiasedness holds by proof across arbitrary player strategies and pre-specified value functions. Applied strictly to chance events, the correction halved single-game score variance on two online platforms, could not be predicted by any of the pre-game predictors tested, and produced account-level prediction intervals that held on future games. Within any fixed group of players, luck correction divides the sample size required for a target precision by the ratio of raw to corrected within-account variance (1.7 to 2.0 times), retrospectively on existing logs without modifying gameplay. Incomplete archives lacking final-hand score transfers remain usable under additional reconstruction assumptions: on complete logs, reconstructing final scores from recorded actions achieves a 0.997 correlation with true outcomes once game-termination selection and player reactions to revealed kan-dora indicators are modelled, and the variance reduction is smaller than complete logs allow. The evaluation also produced several negative and diagnostic findings: static hierarchical posteriors become overconfident one year ahead under skill drift, decision-layer gains observed during development remain unconfirmed in blind testing, blind evaluation uncovered a seat-linkage defect in the Jade Room archive missed during development, and a cross-review after unsealing, with an AI tool that had written none of the code, found implementation errors that the test suite had missed, whose measured effects are reported in Section 8.4.

---

## Data and code availability

All analysed game records are publicly accessible historical logs; neither raw records nor lists of game identifiers are redistributed. The project repository (https://github.com/feierbuqiu/riichiskill) holds the source code of the library (replay engine, chance-node corrections, network architectures and training code, account-level inference, the resampling simulator and the toy game), the analysis and figure scripts listed in Appendix D, tests that run without game records, the aggregated real-account result tables (every cell aggregates at least 20 accounts) and the frozen SHA-256 manifests of the blind tests. Trained weights are withheld because the value networks were trained on Tenhou logs (with the Mahjong Soul networks fine-tuned from them), and Tenhou's published conditions of use do not permit applying its records to services that do not require play on Tenhou (C-EGG, n.d.); SHA-256 digests of the networks applied in the sealed tests appear in the manifests, the six fitted kan-dora parameters of Section 4.12 are released with the result tables, and anyone with legitimate access to logs can train equivalent networks with the released code. The per-decision network of the decision layer is withheld in both code and weights, because a network scoring every legal discard could facilitate automated play. Code written for the particular archives from which the records were obtained, and the account catalogue, are withheld as well; the released library reads per-game mjai event streams and Tenhou XML. Individual-level outputs are not released and no look-up of real accounts is offered: the account-evaluation script works on a table of per-game scores supplied by its user, and its modes that take an internal account number need the withheld catalogue.

Code is distributed under the MIT licence, and this manuscript, its figures and the result tables under the Creative Commons Attribution-NoDerivatives 4.0 licence with explicit permission for faithful translations. Enquiries may be directed through the project repository's issue tracker. Manifest digests for the sealed evaluations are: Tenhou `d1d2d91d47990803ed33a26477c996cf77b62e59f525e2120b5e1ec14a38221d`; Mahjong Soul `07ddb2c05222df330385920b9aa2135ad5f3b1c81eb6df8e5a6622c16180a9f8` (the re-estimated Jade parameters of Section 6.4 are recorded in a second Mahjong Soul manifest of 26 files). The published manifests write the local filesystem paths of the analysis machine relative to the home directory, so manifest-level hashes differ from those printed here while every per-file digest is unchanged. The published copies of four frozen files omit the names of the source files of the records and therefore differ from their digests; the repository lists each omission.

## Ethics statement

This research analyses historical game records exclusively. No game server, platform interface or third-party statistics site was contacted at any stage. Individual-level results remain on the analysis machine; no account identifier, player name, nickname, game identifier or individual estimate appears in this manuscript or any released table, and every reported aggregate cell covering real accounts contains at least 20 accounts; Example 1 shows the corrections of one game with its date, identifier, players and point transfers omitted. No game records, raw archives or game-identifier lists are redistributed, and no trained network is released (Tenhou's conditions of use; C-EGG, n.d.).

## Use of AI tools

This project was carried out by the author with the assistance of large language models: Gemini 4 Neon (Google), Claude Opus 5.5, Claude Fable 5.2 and Claude Sonnet 5.5 (Anthropic), and GPT-6.2 Astra (OpenAI). Gemini 4 Neon took part in the initial formulation of the approach, ran part of the analyses, including the sealed tests, and revised the language of the manuscript. The Claude models wrote most of the code, ran most of the analyses and prepared the first draft. GPT-6.2 Astra reviewed the initial plan and conducted the pre-publication reviews, independently of the tools that wrote the code (Sections 6.4 and 8.4). The author defined the research questions, the measurement requirements of Section 1.2 and the acceptance criteria, and directed the work. The work of each tool was checked by another, and every numerical result is produced by a repository script and was checked against the result tables. The author is responsible for the content of this paper.

---

## References

Berger, J. O., & Wolpert, R. L. (1988). *The likelihood principle* (2nd ed., Lecture Notes–Monograph Series, Vol. 6). Institute of Mathematical Statistics. https://doi.org/10.1214/lnms/1215466210

Billings, D., & Kan, M. (2006). A tool for the direct assessment of poker decisions. *ICGA Journal, 29*(3), 119–142. https://doi.org/10.3233/ICG-2006-29302

Brown, N., & Sandholm, T. (2019). Superhuman AI for multiplayer poker. *Science, 365*(6456), 885–890. https://doi.org/10.1126/science.aay2400

Brown, W. (1910). Some experimental results in the correlation of mental abilities. *British Journal of Psychology, 3*(3), 296–322. https://doi.org/10.1111/j.2044-8295.1910.tb00207.x

Burch, N., Schmid, M., Moravčík, M., Morrill, D., & Bowling, M. (2018). AIVAT: A new variance reduction technique for agent evaluation in imperfect information games. *Proceedings of the AAAI Conference on Artificial Intelligence, 32*(1), 949–956. https://doi.org/10.1609/aaai.v32i1.11481

C-EGG. (n.d.). *Onrain taisen mājan Tenhō: Manyuaru* [Online mahjong Tenhou: Manual]. Retrieved December 7, 2026, from https://tenhou.net/man/

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal, 21*(1), C1–C68. https://doi.org/10.1111/ectj.12097

Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics, 138*(1), 291–311. https://doi.org/10.1016/j.jeconom.2006.05.023

Davidson, J., Archibald, C., & Bowling, M. (2013). Baseline: Practical control variates for agent evaluation in zero-sum domains. In *Proceedings of the 12th International Conference on Autonomous Agents and Multiagent Systems* (pp. 1005–1012). International Foundation for Autonomous Agents and Multiagent Systems.

Efron, B., & Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. *Journal of the American Statistical Association, 70*(350), 311–319. https://doi.org/10.1080/01621459.1975.10479864

Elo, A. E. (1978). *The rating of chessplayers, past and present*. Arco.

Fay, R. E., & Herriot, R. A. (1979). Estimates of income for small places: An application of James–Stein procedures to census data. *Journal of the American Statistical Association, 74*(366a), 269–277. https://doi.org/10.1080/01621459.1979.10482505

Glasserman, P. (2003). *Monte Carlo methods in financial engineering*. Springer. https://doi.org/10.1007/978-0-387-21617-1

Glickman, M. E. (1999). Parameter estimation in large dynamic paired comparison experiments. *Journal of the Royal Statistical Society: Series C (Applied Statistics), 48*(3), 377–394. https://doi.org/10.1111/1467-9876.00159

Heckman, J. J. (1979). Sample selection bias as a specification error. *Econometrica, 47*(1), 153–161. https://doi.org/10.2307/1912352

Henderson, S. G., & Glynn, P. W. (2002). Approximating martingales for variance reduction in Markov process simulation. *Mathematics of Operations Research, 27*(2), 253–271. https://doi.org/10.1287/moor.27.2.253.329

Herbrich, R., Minka, T., & Graepel, T. (2007). TrueSkill™: A Bayesian skill rating system. In B. Schölkopf, J. Platt, & T. Hofmann (Eds.), *Advances in neural information processing systems 19* (pp. 569–576). MIT Press.

Jaegle, A., Gimeno, F., Brock, A., Vinyals, O., Zisserman, A., & Carreira, J. (2021). Perceiver: General perception with iterative attention. In M. Meila & T. Zhang (Eds.), *Proceedings of the 38th International Conference on Machine Learning* (Proceedings of Machine Learning Research, Vol. 139, pp. 4651–4664). PMLR. https://proceedings.mlr.press/v139/jaegle21a.html

Kakade, S., & Langford, J. (2002). Approximately optimal approximate reinforcement learning. In *Proceedings of the Nineteenth International Conference on Machine Learning* (pp. 267–274). Morgan Kaufmann.

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), Article 100804. https://doi.org/10.1016/j.patter.2023.100804

Kurita, M., & Hoki, K. (2021). Method for constructing artificial intelligence player with abstractions to Markov decision processes in multiplayer game of mahjong. *IEEE Transactions on Games, 13*(1), 99–110. https://doi.org/10.1109/TG.2020.3036471

Lavenberg, S. S., & Welch, P. D. (1981). A perspective on the use of control variables to increase the efficiency of Monte Carlo simulations. *Management Science, 27*(3), 322–335. https://doi.org/10.1287/mnsc.27.3.322

Li, J., Koyamada, S., Ye, Q., Liu, G., Wang, C., Yang, R., Zhao, L., Qin, T., Liu, T.-Y., & Hon, H.-W. (2020). *Suphx: Mastering mahjong with deep reinforcement learning* (arXiv:2003.13590). arXiv. https://doi.org/10.48550/arXiv.2003.13590

Lord, F. M., & Novick, M. R. (1968). *Statistical theories of mental test scores*. Addison-Wesley.

Lu, Y., & Li, W. (2024). Mahjong AI competition: Exploring AI application in complex real-world games. In *Proceedings of the Thirty-Third International Joint Conference on Artificial Intelligence* (pp. 8733–8736). International Joint Conferences on Artificial Intelligence Organization. https://doi.org/10.24963/ijcai.2024/1020

Lu, Y., Li, W., & Li, W. (2023). Official International Mahjong: A new playground for AI research. *Algorithms, 16*(5), Article 235. https://doi.org/10.3390/a16050235

Matsumoto, M., & Nishimura, T. (1998). Mersenne twister: A 623-dimensionally equidistributed uniform pseudo-random number generator. *ACM Transactions on Modeling and Computer Simulation, 8*(1), 3–30. https://doi.org/10.1145/272991.272995

Mizukami, N., & Tsuruoka, Y. (2015). Building a computer mahjong player based on Monte Carlo simulation and opponent models. In *2015 IEEE Conference on Computational Intelligence and Games* (pp. 275–283). IEEE. https://doi.org/10.1109/CIG.2015.7317929

Moravčík, M., Schmid, M., Burch, N., Lisý, V., Morrill, D., Bard, N., Davis, T., Waugh, K., Johanson, M., & Bowling, M. (2017). DeepStack: Expert-level artificial intelligence in heads-up no-limit poker. *Science, 356*(6337), 508–513. https://doi.org/10.1126/science.aam6960

Morris, C. N. (1983). Parametric empirical Bayes inference: Theory and applications. *Journal of the American Statistical Association, 78*(381), 47–55. https://doi.org/10.1080/01621459.1983.10477920

Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018). The preregistration revolution. *Proceedings of the National Academy of Sciences, 115*(11), 2600–2606. https://doi.org/10.1073/pnas.1708274114

Ogami, T. (2025). *Efficient performance estimation for mahjong players* [Master's thesis, The University of Tokyo]. UTokyo Repository. https://repository.dl.itc.u-tokyo.ac.jp/record/2013721/files/48236414.pdf

Ogami, T., Amano, K., Nara, R., & Tsuruoka, Y. (2023). Bunsan genshōhō o mochiita mājan ni okeru jitsuryoku suitei [Performance evaluation in mahjong using a variance reduction technique]. In *Gēmu Puroguramingu Wākushoppu 2023 ronbunshū* [Proceedings of the Game Programming Workshop 2023] (pp. 76–82). Information Processing Society of Japan. https://ipsj.ixsq.nii.ac.jp/record/229348/files/IPSJ-GPWS2023015.pdf

Ogami, T., Amano, K., & Tsuruoka, Y. (2024). MJ-DLVAT: A deep learning value assessment technique for mahjong. In *2024 IEEE Conference on Games (CoG)* (pp. 1–8). IEEE. https://doi.org/10.1109/CoG60054.2024.10645601

Quèhún májiàng [Mahjong Soul]. (n.d.). In *Méngniáng bǎikē* [Moegirlpedia]. Retrieved December 4, 2026, from https://zh.moegirl.org.cn/雀魂麻将

Sheppard, W. F. (1899). On the application of the theory of error to cases of normal distribution and normal correlation. *Philosophical Transactions of the Royal Society of London. Series A, Containing Papers of a Mathematical or Physical Character, 192*, 101–167. https://doi.org/10.1098/rsta.1899.0003

Spearman, C. (1910). Correlation calculated from faulty data. *British Journal of Psychology, 3*(3), 271–295. https://doi.org/10.1111/j.2044-8295.1910.tb00206.x

Tang, S.-C., Chen, J.-C., & Wu, I.-C. (2025). An efficient method for assessing the strength of mahjong programs. In *Proceedings of the 17th International Conference on Agents and Artificial Intelligence* (Vol. 2, pp. 124–132). SciTePress. https://doi.org/10.5220/0013112500003890

Totsugeki Tōhoku. (2004). *Kagaku suru mājan* [Scientific mahjong]. Kōdansha.

Totsugeki Tōhoku. (2021). *Shin kagaku suru mājan* [New scientific mahjong]. Hobby Japan.

Waudby-Smith, I., Arbour, D., Sinha, R., Kennedy, E. H., & Ramdas, A. (2024). Time-uniform central limit theory and asymptotic confidence sequences. *The Annals of Statistics, 52*(6), 2613–2640. https://doi.org/10.1214/24-AOS2408

Waudby-Smith, I., & Ramdas, A. (2024). Estimating means of bounded random variables by betting. *Journal of the Royal Statistical Society Series B: Statistical Methodology, 86*(1), 1–27. https://doi.org/10.1093/jrsssb/qkad009

White, M., & Bowling, M. (2009). Learning a value analysis tool for agent evaluation. In *Proceedings of the 21st International Joint Conference on Artificial Intelligence* (pp. 1976–1980). https://www.ijcai.org/Proceedings/09/Papers/326.pdf

Williams, D. (1991). *Probability with martingales*. Cambridge University Press. https://doi.org/10.1017/CBO9780511813658

Zinkevich, M., Bowling, M., Bard, N., Kan, M., & Billings, D. (2006). Optimal unbiased estimators for evaluating agent performance. In *Proceedings of the 21st National Conference on Artificial Intelligence* (pp. 573–578). AAAI Press.

---

## Appendix A. Notation

| Symbol | Meaning |
|---|---|
| $`Y`$ | Score of one seat in one game under a fixed scoring rule |
| $`r`$ | Placement indicator vector of a seat (one-hot over four ranks) |
| $`H_t`$, $`H_{t-}`$ | Full-information history after step $`t`$; history immediately prior to chance node $`t`$ |
| $`U_t`$, $`n_t(c)`$ | Set of unseen tiles; count of unseen tiles of kind $`c`$ |
| $`X_t`$, $`p_t`$ | Realised outcome of chance node $`t`$; its exact conditional distribution |
| $`f`$ | Value function fixed prior to observing the evaluated game |
| $`L_t`$, $`L`$ | Correction at node $`t`$; total game correction $`\sum_t \beta_{k(t)} L_t`$ |
| $`\beta_k`$ | Fixed coefficient for node category $`k`$ |
| $`\hat Y = Y - L`$ | Luck-corrected score |
| $`\tilde Y^{*}`$, $`\tilde Y`$ | Expected final score given an old-format record, $`E[Y \mid \text{record}]`$; its reconstruction used here (Section 4.12), corrected as $`\tilde Y - L`$ |
| $`\mathcal F_{g-1}`$ | Information available prior to the start of game $`g`$ |
| $`D_g`$ | Account's total correction in game $`g`$ |
| $`s^2`$ | Within-account variance of a single game's (raw or corrected) score |
| $`V`$, $`m`$ | Between-account variance and mean of true levels in the reference population |
| $`R`$ | Reliability $`V/(V + s^2/n)`$ |
| $`\bar c(R)`$ | Average pairwise ordering confidence $`\tfrac12 + \arcsin(\sqrt R)/\pi`$ |

## Appendix B. Scoring rules

*Table B1. Tenhou Phoenix room, four-player East–South games (C-EGG, n.d.).*

| Rank | 1st | 2nd | 3rd | 4th |
|---|---:|---:|---:|---:|
| Points at dan $`d`$ | +90 | +45 | 0 | −15(d + 2) |
| 7-dan net points (used here) | +90 | +45 | 0 | −135 |
| 10-dan net points (used here) | +90 | +45 | 0 | −180 |
| Average rank (used here) | 1 | 2 | 3 | 4 |

Stable dan is defined as $`(6p_1 + 3p_2)/p_4 - 2`$, the dan level at which placement distribution $`(p_1, \dots, p_4)`$ has zero expected net points.

*Table B2. Mahjong Soul, four-player South games ("Quèhún májiàng," n.d.). Rank points equal $`\lceil(\text{final points} - 25{,}000)/1{,}000 + \text{placement bonus}\rceil + \text{room bonus}`$, where the fourth-place room bonus is the negative of the rank-specific penalty.*

| | 1st | 2nd | 3rd | 4th |
|---|---:|---:|---:|---:|
| Placement bonus | +15 | +5 | −5 | −15 |
| Jade room bonus | +110 | +55 | 0 | −165 / −180 / −195 (Master 1 / 2 / 3) |
| Throne room bonus | +120 | +60 | 0 | −210 / −225 / −240 (Saint 1 / 2 / 3) |
| Jade, Master 2 (used here): placement bonus plus room bonus; the score term is added | +125 | +60 | −5 | −195 |
| Throne, Saint 2 (used here): placement bonus plus room bonus; the score term is added | +135 | +65 | −5 | −240 |

## Appendix C. Proofs and derivations

**Proof of Proposition 3.** Let $`\mu_A, \mu_B`$ be independent draws from $`\mathcal N(m, V)`$, observed via independent noisy sample averages with common reliability $`R`$. Each posterior mean is $`\hat m_i = m + R(\bar x_i - m)`$, with $`\mathrm{Var}(\hat m_i) = R^2(V + s^2/n) = RV`$ and posterior standard deviation $`d = \sqrt{V(1-R)}`$. The posterior probability that account A exceeds account B is $`p = \Phi\big((\hat m_A - \hat m_B)/(\sqrt2\, d)\big)`$, and the posterior confidence in the favoured ordering is $`\Phi(|\hat m_A - \hat m_B|/(\sqrt2\, d))`$. Writing $`\hat m_A - \hat m_B = \sqrt{2RV}\, Z`$ with $`Z \sim \mathcal N(0,1)`$ expresses this confidence as $`\Phi(a|Z|)`$ where $`a = \sqrt{R/(1-R)}`$. Introducing $`W \sim \mathcal N(0,1)`$ independent of $`Z`$,

```math
E[\Phi(a|Z|)] = 2\int_0^\infty \Phi(az)\varphi(z)\,dz = 2\,P(Z > 0,\ W \le aZ) = 2\Big[\tfrac12 - P(Z > 0,\ W - aZ > 0)\Big].
```

The pair $`(Z, W - aZ)`$ is bivariate normal with correlation $`-a/\sqrt{1+a^2}`$. Applying Sheppard's (1899) orthant formula $`P(U>0, V>0) = \tfrac14 + \arcsin(\rho)/(2\pi)`$ yields $`P(Z>0, W-aZ>0) = \tfrac14 - \arctan(a)/(2\pi)`$, giving $`E[\Phi(a|Z|)] = \tfrac12 + \arctan(a)/\pi = \tfrac12 + \arcsin(\sqrt R)/\pi`$. Ordering by posterior means is accurate precisely when $`\hat m_A - \hat m_B`$ and $`\mu_A - \mu_B`$ share the same sign; since their correlation equals $`2RV/\sqrt{2RV \cdot 2V} = \sqrt R`$, the same orthant formula gives probability $`2\big[\tfrac14 + \arcsin(\sqrt R)/(2\pi)\big]`$, matching expected confidence. Finally, $`\Phi(a|Z|) \ge c`$ holds if and only if $`|Z| \ge \Phi^{-1}(c)/a`$, which occurs with probability $`2[1 - \Phi(\Phi^{-1}(c)\sqrt{(1-R)/R})]`$. ∎

**Bivariate posterior with a decision score.** Suppose $`(\mu_i, \tau_i)`$ are jointly normal across accounts with means $`(m, m_T)`$, variances $`(V, V_T)`$ and covariance $`C`$, and we observe $`\bar x_i = \mu_i + \varepsilon`$ and $`\bar t_i = \tau_i + \eta`$ with noise variances $`s^2/n`$ and $`s_T^2/n_T`$ and noise covariance $`c_n`$. Setting $`\Sigma = \begin{pmatrix} V + s^2/n & C + c_n \\ C + c_n & V_T + s_T^2/n_T \end{pmatrix}`$ and $`(k_1, k_2) = (V, C)\,\Sigma^{-1}`$, multivariate normal conditioning yields $`E[\mu_i \mid \bar x_i, \bar t_i] = m + k_1(\bar x_i - m) + k_2(\bar t_i - m_T)`$ and $`\mathrm{Var}(\mu_i \mid \bar x_i, \bar t_i) = V - k_1 V - k_2 C`$. Population parameters are estimated via account-level cross-fitting.

**Record length in the prior: a two-type example.** Consider an account whose per-game success probability is either $`1/4`$ or $`3/4`$ with equal prior probability, playing until its first success up to a maximum of two games. Observing success in game 1 followed by stopping yields an exact posterior probability of 0.75 for the high type. However, stopping after game 1 has probability 0.75 for the high type and 0.25 for the low type; consequently, a prior constructed from accounts of length 1 already assigns probability 0.75 to the high type, and updating this prior with the likelihood of game 1 inflates the posterior to $`0.75 \times 0.75 / (0.75 \times 0.75 + 0.25 \times 0.25) = 0.90`$. Analogously, conditioning the prior on accounts reaching two games implies failure in game 1, placing prior probability 0.25 on the high type; following a failure–success sequence (whose likelihood is equal under both types), the posterior remains at 0.25 against the true value of 0.50. Under result-dependent stopping, indexing the prior by record length therefore double-counts information already contained in the observed trajectory.

## Appendix D. Reproduction map

Paths are relative to the project root; `~/riichiskill/` denotes the data directory on the analysis workstation.

| Result | Table or figure | Result files | Script |
|---|---|---|---|
| Replay, scoring and transitions | Table 7 | [`results/replay_checks/`](../results/replay_checks/), [`results/scoring_checks/`](../results/scoring_checks/), [`results/ms2/`](../results/ms2/) | [`scripts/replay/`](../scripts/replay/), [`scripts/scoring/`](../scripts/scoring/), [`scripts/ms/replay/`](../scripts/ms/replay/) |
| Wall reconstruction and whole-wall uniformity | Table 7, Section 7.2 | [`results/wall_checks/`](../results/wall_checks/) | [`scripts/wall/`](../scripts/wall/) |
| Calibration of chance nodes | Figure 3 | [`results/replay_checks/calibration_cell_tile.csv`](../results/replay_checks/calibration_cell_tile.csv), [`results/ms2/calib_*.csv`](../results/ms2/) | [`scripts/replay/`](../scripts/replay/), [`scripts/ms/replay/`](../scripts/ms/replay/) |
| Toy game and planted errors | Figure 4, Table 8 | [`results/toy/`](../results/toy/) | [`scripts/toy/`](../scripts/toy/), [`tests/toy/`](../tests/toy/) |
| Sealed blind tests | Figures 5, 9; Tables 12–14 | [`results/sealed_th/`](../results/sealed_th/), [`results/sealed_ms/`](../results/sealed_ms/), [`results/freeze/`](../results/freeze/) | Frozen scripts listed in manifests |
| Variance ratios and ablations | Tables 9, 10; Figure 6 | [`results/luck_big/`](../results/luck_big/), [`results/ms4/`](../results/ms4/), [`results/ms5/`](../results/ms5/) | [`scripts/luck2/`](../scripts/luck2/), [`scripts/ms/luck/`](../scripts/ms/luck/), [`scripts/ms/luck5/`](../scripts/ms/luck5/) |
| Category shares and observable luck | Figure 7, Table 11 | [`results/val7/`](../results/val7/) | [`scripts/val/run_val7.py`](../scripts/val/run_val7.py) |
| Pre-game unpredictability (development) | Table 12 | [`results/acc/acc2_unpredictability_and_thm6.csv`](../results/acc/acc2_unpredictability_and_thm6.csv) | [`scripts/acc/run_acc123.py`](../scripts/acc/run_acc123.py) |
| Synthetic accounts and stopping | Figure 8 | [`results/acc2b/`](../results/acc2b/) | [`scripts/acc/run_acc2b.py`](../scripts/acc/run_acc2b.py) |
| Simulated league | Figure 10 | [`results/rep0/`](../results/rep0/) | [`scripts/rep/run_rep0_league.py`](../scripts/rep/run_rep0_league.py) (seed 20261205) |
| Resolution and fixed-population sample sizes | Figures 11, 12; Tables 15, 16 | [`results/ind4/step5_*.csv`](../results/ind4/), [`results/ind_final/`](../results/ind_final/) (Jade, final score: within-account variances, old and new values), [`results/paper/fig12_fixed_population.csv`](../results/paper/fig12_fixed_population.csv), [`results/closeout/fixed_population_needed_hanchan.csv`](../results/closeout/fixed_population_needed_hanchan.csv) (including the Tenhou rows of Section 7.8, from [`results/acc/acc1_reliability_and_variance.csv`](../results/acc/acc1_reliability_and_variance.csv)) | [`scripts/closeout/fixed_population_table.py`](../scripts/closeout/fixed_population_table.py), [`scripts/ms/ind/v7_70_tables.py`](../scripts/ms/ind/v7_70_tables.py), [`scripts/ms/ind/run_jade_final_rebuild.sh`](../scripts/ms/ind/run_jade_final_rebuild.sh), [`scripts/ms/ind/final_*.py`](../scripts/ms/ind/), [`scripts/paper/make_figures.py`](../scripts/paper/make_figures.py) |
| Decision layer | Figure 13, Table 17 | [`results/dec2/stage3_disc/`](../results/dec2/stage3_disc/), [`results/dec3_final/corrected/`](../results/dec3_final/corrected/) and [`results/dec_final/`](../results/dec_final/) (Jade, final score as referee), [`results/dec4/`](../results/dec4/) | Not released (see Data and code availability) |
| Final score of old-format logs: reconstruction, validation, Jade variance ratios and sealed re-analysis | Sections 3.1, 4.12, 7.4, 7.5; Table 5; Table 9 | [`results/ms_final/`](../results/ms_final/) (`validate_A.csv`, `kan_tilt.json`, `kan_tilt_fit.csv`, `jade_vr_dev.csv`, `jade_vr_sealed.csv`, `jade_s2.csv`, `jade_level_scale.csv`, `jade_sealed_unpred.csv`) | [`src/riichiskill/ms/final/reconstruct.py`](../src/riichiskill/ms/final/reconstruct.py), [`scripts/final/`](../scripts/final/), [`tests/ms/final/test_reconstruct.py`](../tests/ms/final/test_reconstruct.py) |
| Single-game illustration and ranking-list inflation | Example 1, Section 7.6 | Example 1: a per-game table, not released (a single game); Section 7.6: [`results/sim/exp4_top_inflation.csv`](../results/sim/exp4_top_inflation.csv) | [`scripts/val/run_val7.py`](../scripts/val/run_val7.py), [`scripts/sim/`](../scripts/sim/) |
| Slope-implied pairwise accuracy | Section 7.6 | [`results/sealed_th/slope_implied_pairwise.csv`](../results/sealed_th/slope_implied_pairwise.csv) | [`scripts/checks/slope_implied_pairwise.py`](../scripts/checks/slope_implied_pairwise.py) |
| Permutation reference for the unpredictability statistics | Table 12, Section 7.5 | [`results/t11_perm/`](../results/t11_perm/) (`table11_permutation.csv`, `table11_seedavg_permutation.csv`), [`results/ms_final/jade_sealed_unpred.csv`](../results/ms_final/jade_sealed_unpred.csv) | [`scripts/final/t11_perm_*.py`](../scripts/final/), [`scripts/final/jade_final_sealed_unpred.py`](../scripts/final/jade_final_sealed_unpred.py) |
| Measured effect of converter-period and red-five fixes | Section 8.4 | [`results/remeasure_20261207/`](../results/remeasure_20261207/) | [`scripts/checks/remeasure_20261207_era_redfive.py`](../scripts/checks/remeasure_20261207_era_redfive.py), [`scripts/checks/remeasure_20261207_sealed.py`](../scripts/checks/remeasure_20261207_sealed.py) |
| Dan boundaries, scoring rules and overlap | Figure 14, Table 18 | [`results/acc/c9_*.csv`](../results/acc/) | [`scripts/acc/run_acc_c9_boundaries.py`](../scripts/acc/run_acc_c9_boundaries.py) |
| Jade seat-linkage defect | Figure 15 | [`results/paper/jade_seat_linkage_weekly.csv`](../results/paper/jade_seat_linkage_weekly.csv) | [`scripts/paper/extract_jade_seat_series.py`](../scripts/paper/extract_jade_seat_series.py), [`scripts/checks/audit_1207_scramble.py`](../scripts/checks/audit_1207_scramble.py) |
| Robustness audits | Table 19 | [`results/final_report/audit_1207_*.txt`](../results/final_report/) | [`scripts/checks/audit_1207_*.py`](../scripts/checks/) |
| Post-review corrections and re-analyses | Sections 3.1, 6.4, 7.3, 7.5, 7.6 | [`results/sealed_ms/recheck_20261207_test1_throne.csv`](../results/sealed_ms/recheck_20261207_test1_throne.csv), [`results/sealed_th/recheck_20261207_*.csv`](../results/sealed_th/) | [`scripts/checks/recheck_20261207_throne_start.py`](../scripts/checks/recheck_20261207_throne_start.py), [`scripts/checks/recheck_20261207_tenhou_exante.py`](../scripts/checks/recheck_20261207_tenhou_exante.py), [`tests/ms/luck/test_fixes_20261207.py`](../tests/ms/luck/test_fixes_20261207.py) |
| All figures | Figures 3–15 | [`paper/figures/`](figures/), [`results/paper/fig*.csv`](../results/paper/) | [`scripts/paper/make_figures.py`](../scripts/paper/make_figures.py) |
