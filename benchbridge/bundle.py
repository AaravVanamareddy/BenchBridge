"""Export the validated additive model for retrospective and prospective requests."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .analyze import load, windows
from .model import RotationDesign, WinCurve, fit_margin, matrix, person


def write_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def exposure_tables(train, last_season):
    player_games = defaultdict(set)
    player_minutes = defaultdict(int)
    fives = defaultdict(dict)
    roster = defaultdict(dict)
    for row in train.itertuples():
        for side in ("home", "away"):
            team = getattr(row, side)
            names = getattr(row, side + "_five").split("|")
            ids = [person(name) for name in names]
            for pid in ids:
                player_games[pid].add(row.game)
                player_minutes[pid] += 1
            if row.season == last_season:
                key = "|".join(sorted(ids))
                totals = fives[team].setdefault(key, [0, set()])
                totals[0] += 1
                totals[1].add(row.game)
                for pid, name in zip(ids, names):
                    roster[team][pid] = name
    individual = {p: [count, len(player_games[p])] for p, count in player_minutes.items()}
    team_fives = {team: {k: [n, len(g)] for k, (n, g) in lineups.items()}
                  for team, lineups in fives.items()}
    return individual, team_fives, {t: sorted(v.values()) for t, v in roster.items()}


def snapshot(states, output, last_season, alpha, residuals, league_gate):
    train = windows(states, range(2020, last_season + 1))
    design = RotationDesign(train)
    x = matrix(design.blocks(train), "lineups")
    model = fit_margin(x, train.change, alpha)
    _, game = np.unique(train.game.to_numpy(dtype=str), return_inverse=True)
    n_games = int(max(game)) + 1
    rng = np.random.default_rng(43)
    draws = []
    for _ in range(500):
        weights = np.bincount(rng.integers(n_games, size=n_games), minlength=n_games)[game]
        fitted = fit_margin(x, train.change, alpha, weights)
        draws.append(np.r_[fitted.intercept_, fitted.coef_].round(9).tolist())
    curve = WinCurve().fit(load(states, range(2002, last_season + 1),
                                ["period", "clock", "margin", "win"])).model
    history, fives, rosters = exposure_tables(train, last_season)
    data = dict(version=1, trained_through=train.date.max(), season_start=last_season,
                players=design.vocabulary, parameters=np.r_[model.intercept_, model.coef_].tolist(),
                bootstrap=draws, win_intercept=curve.intercept_.item(),
                win_coefficients=curve.coef_[0].tolist(), residuals=residuals.tolist(),
                default_pace=float(train.pace.median()), league_gate=league_gate,
                history=history, team_fives=fives, historical_rosters=rosters)
    path = output / f"model_through_{last_season + 1}.json"
    write_json(path, data)
    print(f"Built {path} from {len(train):,} stable minutes", flush=True)


def build(states=Path("build/audited"), output=Path("build/results")):
    report = json.loads((output / "validation.json").read_text(encoding="utf-8"))
    if report["selected_model"] != "lineups":
        raise ValueError("The export implements the validated additive lineup model.")
    alpha = next(r["penalty"] for r in report["model_comparison"] if r["model"] == "lineups")
    train, val = windows(states, range(2020, 2024)), windows(states, [2024])
    design = RotationDesign(train)
    model = fit_margin(matrix(design.blocks(train), "lineups"), train.change, alpha)
    noise = val.change.to_numpy() - model.predict(matrix(design.blocks(val), "lineups"))
    residuals = np.quantile(noise, (np.arange(99) + .5) / 99)
    residuals -= residuals.mean()
    gate = min(report["test_mse_improvement_interval"][0], report["bench_improvement_interval"][0]) > 0
    for last_season in (2024, 2025):
        snapshot(states, output, last_season, alpha, residuals, gate)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        build()
