# Project status

## Analysis and repository

The organizer files have been audited across all 24 seasons. The repository contains a minute-extraction pipeline, a chronological comparison of scoring models, a score-and-clock win-probability model checked on held-out games, a league-wide replay search and local data exports for a static dashboard. The tests cover lineup attribution, boundary events, competition identifiers, date normalization, venue orientation, and recomputation of support from earlier games.

The selected one-minute scoring model uses score, clock, pace and a regularized contribution for each player on both sides. The interaction model lost to the additive lineup model on the selection season. A fixed pair therefore keeps its order when only the score changes. The decision tool should show how much the substitution matters at that score and whether the evidence clears the uncertainty threshold. Swapping the team or resting starter can change the pair being compared.

The league-wide advantage on squared error was small. Mean absolute error favored the situation-only model. The stable-minute restriction also excludes many close late-game minutes. Use “estimated advantage if the five stay together for one minute” in the pitch. The observational comparison cannot establish the causal impact of a substitution.

The dashboard accepts a coach's own lineup and available reserves for all 30 teams. Read `build/results/LEAGUE_REPORT.md` for the actual-stoppage audit and `build/results/REPORT.md` for model selection and the original six demo pairs. The two fitted snapshots and selected starting scenarios are approved for judge-accessible hosting. The JavaScript implementation matched all 31 archived Python results. Browser checks covered team changes, planning mode, edited lineups, clock validation and mobile layout.

## Remaining competition deliverables

- Prepare the five-minute deck and short separate demo around one real rotation and one contrasting situation. Include the GitHub Pages hyperlink in the deck.
- Submit the GitHub repository URL in the repository field and the deck through the deliverables upload. The deck and repository freeze is December 3, 2026 at noon Pacific. Faculty judging is December 4.

The scope and presentation timing use the team's supplied organizer clarification allowing all provided seasons, organizer data only, and a separate demo after the five-minute pitch. The internal-round PDFs prescribe a functioning hosted dashboard, documented code/dependencies and AI disclosure, plus the executive deck.
