# Measuring the next rotation decision

## Metric

**One-minute replacement advantage** compares the estimated probability of ultimately winning with reserve A versus reserve B, one game-clock minute after the decision. Report the difference in **percentage points**, from the team making the substitution's perspective. Hold the four teammates, opposing five, score, time, venue and pre-decision pace fixed. Both candidate lineups are assumed to play the entire minute. The starter must have started this game and be off court in the comparison.

1. Predict the next minute's home-minus-away scoring change under each lineup.
2. For each prediction, add scoring noise sampled at 99 evenly spaced quantiles from the validation residual distribution. Center the quantiles at zero. For every resulting end margin, evaluate the historical score-and-clock win curve at the end clock. Average those probabilities.
3. Subtract B's probability from A's and multiply by 100. Reverse the sign for an away-team comparison. A difference of 0.3 percentage points corresponds to a probability difference of 0.003. This is a conditional model contrast, with no causal identification.

Subtracting the expected movement of a generic team after a substitution answers a different question. Here the reference is the **other named available reserve**. Equal exposure time makes the unit consistent, the unchanged-lineup rule limits attribution to the intended players, and the win curve gives the same expected point a different value depending on the clock and score. Observed minute outcomes validate the forecast for the lineup that played. The alternative outcome is unobserved.

## Event processing

- All source rows are inventoried. The zero-padded game ID prefix `002` selects regular-season games. The supplied label cross-tab shows regular-season tournament fixtures sharing that prefix and separate prefixes for the cup final, play-in and playoffs.
- The opening five on each side defines that game's starters. The pipeline uses the ten lineup columns. It handles paired substitution rows and newer separate entry/exit rows by tracking lineup changes and explicit substitutions. Distinct names and ten occupied slots are required. Older files identify home and away teams through the team credited with scoring on each side. Newer files supply explicit team names.
- Each regulation quarter yields up to twelve nonoverlapping clock-aligned minutes. The start state includes all events at its exact clock. The end includes events at the ending clock. Substitutions or invalid/changed lineups after the start through the end exclude the minute from scoring analysis. A substitution at the end boundary excludes the preceding minute conservatively. No minute crosses a quarter. A substitution between two otherwise identical lineups also breaks the minute.
- Final score, including overtime where present, determines the game outcome. Overtime minutes are outside the forecast domain. Incomplete games, invalid openings, invalid clocks and scoreboard reversals are screened. Periods with incomplete endpoints or backward clock movement are skipped. The inventory records exclusions. Data coverage follows what the organizers supplied.
- Pre-minute pace approximates possessions per team per 48 minutes. Through the start clock, count shots plus turnovers plus 0.44 times free throws minus offensive rebounds across both sides. Add eight combined possessions and two minutes of exposure as a 96-possession pace prior, then scale by 24. The event-based proxy can count team rebounds and inherits the recording conventions of each season.

## Model selection and validation

The win curve is logistic regression trained on minute starts from 2002–03 through 2024–25. Inputs are score margin scaled by the square root of remaining regulation time, a home-court term varying with time, and a late-game margin term. Brier score, a ten-bin calibration table and mean absolute bin calibration error use the untouched 2025–26 outcomes. Home win frequency in training is the constant forecast benchmark. Repeated states from a game share its eventual outcome.

The scoring models train initially on 2020–21 through 2023–24. Recent data improves roster relevance. The 2024–25 season chooses the model and regularization strength by lowest one-minute margin RMSE. The selected specification is refit through 2024–25. The final 2025–26 season is used once for model evaluation. The fixed candidate families are:

| Model | Information available at the start of the minute |
|---|---|
| Situation | Home intercept, score margin, elapsed regulation time, cumulative pace, closeness and late-game margin interactions |
| Lineups | Situation plus a regularized coefficient for each player, with opposite signs for home and away |
| Lineups and interactions | Lineups plus player effects varying with team lead, pace and late-game closeness |

Player names are normalized for accents, punctuation and casing. An unseen player gets the pooled zero adjustment. Ridge regression shrinks estimates with limited exposure. The model includes opponents and teammates through their individual contributions. It does not estimate a unique effect for each five-on-five matchup. In the additive lineup model, changing score or clock can change the **size** of the win-probability advantage while preserving reserve order. A reversal requires a supported interaction.

The uncertainty check resamples whole test games 500 times to compare mean squared errors. It runs on all stable minutes and on minutes with at least one reserve on court. Either interval including zero prevents a named recommendation. Inspect the situational breakdown before describing late-game performance. Calibration of the win curve and scoring accuracy address different parts of the calculation. Neither directly validates a counterfactual player swap.

## Replay selection and confidence

The case generator operates league-wide. For each 2025–26 team it searches for two reserves observed with the exact same four teammates while the same starter rests. Before the replay game, each reserve must have at least 12 eligible minutes across at least five games in that configuration. The count describes observed support for the four teammates and resting starter across varying opponents and game states. It makes no claim about the number of matching close games.

Each game supplies potential replay anchors, excluding the last regulation minute. Both reserves must have played a stable minute that game, come off the bench that game, and have a name seen in model training. The screen prioritizes the smaller of the two prior game counts, then the smaller minute count, then the closer starting score. The candidate's next-minute scoring, game outcome and modeled advantage do not select the anchor. The roster check uses retrospective game participation. A proposed live substitution would additionally require the coach to confirm availability. The first exploratory screen required a close second-half March or April anchor and found no eligible comparisons. The final screen searches all dates with rolling pregame evidence, retaining the same minimum historical support.

For each supported team the export includes the recorded situation and three fourth-quarter scenarios at 4:00, with the team ahead by six, tied, or behind by six. The presets hold the opponent, teammates and recorded pace fixed. Preset scores are hypothetical. Only the source situation is historical.

The reported pair interval takes the central 95% of 500 whole-game refits of the margin model. Each refit bootstraps training games with replacement. The win curve, scoring noise, model choice and replay are held fixed. The interval describes model-estimation sensitivity conditional on those choices. It excludes roster drift, injury, fatigue, coaching selection, systematic modeling error and multiple-comparison adjustment. Outcome noise is larger than the uncertainty about the average. If the pair interval includes zero, the tool should present both options without naming a winner.

## On-demand decisions

### Recency sensitivity check

Run `python -m benchbridge.recency` after minute extraction. Holding the one-minute target, lineup features and win curve fixed, we compared exponential game-date weights with half-lives of 90, 180, 365 and 730 days. We normalized weights to mean one and tried ridge penalties of 100, 500, 2000 and 8000 for each. Training through 2023–24 and selecting by overall 2024–25 RMSE favored 730 days and penalty 2000. Both the challenger and the deployed equal-weight model were then refit through 2024–25.

Across 31,143 stable 2025–26 minutes the RMSE was 2.58110 for the deployed model and 2.58090 for the challenger. Among 877 fourth-quarter minutes starting within five points with 1:01–6:00 remaining, it was 2.36170 and 2.36384 respectively. In the target subset the challenger's mean squared error reduction was −0.01010 (95% whole-game bootstrap interval −0.02275 to +0.00181). We retained equal weighting. This follow-up reuses the prior chronological evaluation season. It measures scoring accuracy for observed lineups; the outcome under a different substitution is unobserved.

The field of candidates comes from the coach. The historical six-pair export uses additional exact-lineup support requirements for case selection. A custom query can use any of the 30 teams and any eligible names, including after a trade. The four teammates, opposing five, outgoing starter and reserves must be distinct. The query assumes the coach has already decided to rest the starter. Inputs can use any second on the clock within the supported one-minute horizon. The model makes no estimate of fatigue, future foul risk or the value of keeping the starter on the court.

The frozen replay model uses scoring data from 2020–21 through 2024–25. A separate planning snapshot refits the same specification and penalty through 2025–26, including that season's rookies where data exists. Each win curve uses all available regular seasons through its respective cutoff. The scoring-noise distribution remains fixed from validation. The replay snapshot reproduces the original historical pair estimates. Validation statistics refer to that frozen model. Prospective performance of the updated snapshot requires later games.

Every modeled candidate receives an expected team net-point change and a win-probability gap behind the top modeled candidate. Individual evidence counts cover the scoring training seasons. Exact-five counts cover the team's most recent training season, across starter/bench roles, opponents and game states. A candidate needs 12 stable training minutes and five training games for a supported comparison. A previously unseen reserve receives no numeric estimate. Unseen players among the nine fixed players receive the pooled adjustment and are flagged. Their uncertain contribution affects the size of the probability difference; under the additive model the common adjustment cancels from reserve ordering.

The custom shortlist accounts for comparing multiple reserves. Within the candidates meeting the exposure floor, compute the coefficient estimation error for every player in each of 500 whole-game bootstrap refits. The 95th percentile of the within-draw range of errors supplies a common uncertainty bound for all pairwise differences in expected net points for that request. Retain every candidate within that bound of the top estimate. Limited-history candidates also remain on the shortlist, with the limitation shown. The strongest supported candidate can be identified within the experienced subset. A full recommendation requires the global validation checks, sufficient history for every candidate and one separated leader. The top-two probability interval is a descriptive pairwise interval. It can differ from the simultaneous shortlist rule. These intervals quantify sampling uncertainty conditional on the fitted specification and do not correct for confounding or unmeasured player attributes.

## Stoppage-level audit

The audit uses the frozen model at actual 2025–26 regulation stoppages. It identifies one starter leaving for one reserve on the coaching team, with a valid ten-player lineup when play resumes. The opposing team may also substitute. Alternatives are reserves who had already appeared on court that game and were off court after the swap. The actual entrant is included. This availability proxy can miss a bench player who has yet to appear or include someone who later became unavailable. The live scorer uses the coach's declared options. The outgoing starter, time horizon, alternative availability and other exclusions are counted by team.

Coverage uses every such decision. Scoring error uses the subset with a modeled actual entrant and an unchanged lineup for the full subsequent 60 seconds. It compares the observed team's scoring change to both fitted forecasts. The test clusters overlapping situations by game when bootstrapping the difference in mean squared errors. Close decisions are within five points in the last six regulation minutes, subject to the same full-minute rule. The audit reuses the held-out season at a more decision-relevant set of moments. It cannot observe the points an unchosen lineup would have scored.

## Dashboard integration

`RotationEngine.compare(request)` in `benchbridge/compare.py` is the reference scorer and `team_examples.json` contains fixed integration examples. Each JSON snapshot stores seven initial parameters (intercept and the six ordered situation features from `situation_features`), followed by one coefficient per normalized player ID in `players` index order. Bootstrap rows follow the same order. The win curve uses the three features in `WinCurve.features` and the supplied scoring residuals. The snapshots are plain JSON for static hosting; a browser implementation should reproduce the reference forecasts before deployment. Historical roster suggestions describe participation during the latest training season. They do not establish present team membership or game-day eligibility.
