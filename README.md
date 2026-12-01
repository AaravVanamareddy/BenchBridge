# BenchBridge

**[Open the interactive dashboard](https://aaravvanamareddy.github.io/BenchBridge/)** · [Methodology](METHODOLOGY.md)

BenchBridge compares a coach's available reserves for the fifth spot alongside four named teammates. Given the same score, clock, opponent and pace, it estimates the next-minute advantage for each option, shows a shortlist and identifies a preferred reserve when the full comparison supports one.

## Reproduce the analysis

Use Python 3.12.5. Place the organizer's season CSVs anywhere under `data/`, including their original nested folders. The pipeline consumes files ending in `_combined_stats.csv`. It reads the originals in place.

```powershell
uv venv --python 3.12.5 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m benchbridge.prepare
.\.venv\Scripts\python -m benchbridge.analyze
.\.venv\Scripts\python -m benchbridge.bundle
.\.venv\Scripts\python -m benchbridge.league
.\.venv\Scripts\python -m benchbridge.dashboard
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m benchbridge.compare build/results/example_request.json
```

Preparation streams one file per worker and writes one compact Parquet table per season. Use `--workers 1` on a memory-constrained machine. The four build steps use chronological splits and fixed bootstrap seeds; rerun them in the order above after changing the data.

## Ask a new substitution question

Edit a copy of `build/results/example_request.json`. Supply the team abbreviation, venue, outgoing starter, four teammates, five opponents, available reserves, quarter, seconds left in the quarter, and team lead (negative when trailing). Pace is optional and defaults to the training median. The coach identifies the available reserves and game-specific starter. Historical team lists can suggest names, including players who changed teams. Confirm actual game rosters before use.

Run `python -m benchbridge.compare path/to/request.json`. Planning uses the model fitted through the 2025–26 regular season. To replay a 2025–26 decision, include its ISO date in `as_of` and pass `--model build/results/model_through_2025.json`. A decision needs one full minute left in the quarter and must end before the final regulation buzzer.

## Read the results

| Local output | What it contains |
|---|---|
| `build/results/REPORT.md` | Findings, validation and decision coverage |
| `build/audited/inventory.csv` | Source rows, games, exclusion counts and eligible minutes by season |
| `build/audited/competition_labels.csv` | Cross-check of game IDs against the organizer's competition labels |
| `build/results/model_comparison.csv` and `validation_trials.csv` | Chronological selection and test errors |
| `build/results/win_calibration.csv` and `context_checks.csv` | Win-probability reliability, stable-minute coverage and performance by situation |
| `build/results/scenarios.json` | Compact input for a future web dashboard, with named lineups, support, pairwise estimates, intervals and decision status |
| `build/results/validation.json` | Machine-readable aggregate findings |
| `build/results/LEAGUE_REPORT.md` and `team_coverage.csv` | Decisions, single preferences, shortlists and observed next-minute error across all 30 teams |
| `build/results/model_through_2025.json` and `model_through_2026.json` | Portable fitted parameters, bootstrap draws, win curve, historical names and exposure, for replay and subsequent planning respectively |
| `build/results/team_examples.json` and `pressure_example.json` | One held-out request per team and a close-game illustration, each with a reference result |
| `build/results/example_request.json` | Editable hypothetical planning request using a lineup from the supplied data |

[Methodology](METHODOLOGY.md) defines the metric, validation and support rules. [Project status](PROJECT_STATUS.md) tracks the competition deliverables.

## GitHub and competition materials

The repository includes the analysis scripts, dependency pins, methodology, tests, dashboard source and deployable website. GitHub Pages serves `main /docs`. That folder includes the three approved derived JSON assets needed by the browser. Raw organizer data, competition documents, local environments and intermediate analysis outputs are excluded. Running the website requires only the repository files. Reproducing the analysis requires an authorized copy of the source CSVs.

The submission form has a repository field and a deliverables upload. Enter the shareable GitHub URL in the repository field. Upload the executive deck as PDF or PowerPoint and include the live dashboard hyperlink on a slide as well as in this README. Aim for five minutes of slides to fit the timing guidance provided to the team. The live demo follows separately.

## Run the dashboard locally

Run `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open `http://127.0.0.1:8000/`. This is an offline fallback on the presentation laptop. The GitHub Pages link runs independently of that laptop. After edits to the dashboard source or models, run `python -m benchbridge.dashboard` to refresh the Pages folder. After regenerating the analysis, use `node tests/dashboard.mjs` to check browser-model parity against all 30 team replays and the Toronto timeout.

## AI tool disclosure

OpenAI ChatGPT and Codex assisted with product framing, code, documentation, tests, and execution of the local analysis. The inputs are the organizer-provided play-by-play files. The team should review the code, rerun the analysis, and be prepared to defend the metric and its limits.
