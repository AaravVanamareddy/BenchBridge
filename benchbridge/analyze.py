"""Fit, evaluate, and export the decision-tool inputs from the local minute tables."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .model import (MODELS, RotationDesign, WinCurve, fit_margin, game_interval,
                    matrix, rmse, time_left)
from .scenarios import choose_scenarios, expected_win, scenario_inputs


def load(folder, years, columns=None):
    return pd.concat([pd.read_parquet(folder / f"{y}.parquet", columns=columns) for y in years],
                     ignore_index=True)


def windows(folder, years):
    return load(folder, years).dropna(subset=["change"]).reset_index(drop=True)


def evaluate_win(states, output):
    cols = ["margin", "period", "clock", "win", "game"]
    train = load(states, range(2002, 2025), cols)
    test = load(states, [2025], cols)
    curve = WinCurve().fit(train)
    prob = curve.probability(test.margin, time_left(test))
    test = test.assign(predicted=prob, bucket=np.minimum(9, (prob*10).astype(int)))
    bins = test.groupby("bucket").agg(minutes=("win", "size"), predicted=("predicted", "mean"),
                                     home_win_fraction=("win", "mean"))
    bins.to_csv(output / "win_calibration.csv")
    prior = float(train.groupby("game", sort=False).win.first().mean())
    result = dict(test_states=len(test), test_games=test.game.nunique(),
                  brier=float(np.mean((prob - test.win)**2)),
                  home_prior_brier=float(np.mean((prior - test.win)**2)),
                  calibration_error=float(np.average(abs(bins.predicted - bins.home_win_fraction),
                                                     weights=bins.minutes)))
    return curve, result


def tune(train, validation):
    design = RotationDesign(train)
    blocks = design.blocks(train), design.blocks(validation)
    results, selected = [], {}
    for kind in MODELS:
        x, v = [matrix(b, kind) for b in blocks]
        for alpha in ([1.] if kind == "situation" else [100., 500., 2000., 8000.]):
            estimate = fit_margin(x, train.change, alpha).predict(v)
            loss = rmse(validation.change, estimate)
            results.append(dict(model=kind, penalty=alpha, validation_rmse=loss))
            if kind not in selected or loss < selected[kind][0]:
                selected[kind] = loss, alpha, estimate
    return selected, results


def test_models(train, test, selected, output):
    design = RotationDesign(train)
    blocks = design.blocks(train), design.blocks(test)
    fits, predictions, metrics = {}, {}, []
    for kind in MODELS:
        x, v = [matrix(b, kind) for b in blocks]
        fit = fit_margin(x, train.change, selected[kind][1])
        pred = fit.predict(v)
        fits[kind], predictions[kind] = fit, pred
        metrics.append(dict(model=kind, penalty=selected[kind][1],
                            validation_rmse=selected[kind][0], test_rmse=rmse(test.change, pred),
                            test_mae=float(np.mean(abs(test.change - pred)))))
    pd.DataFrame(metrics).to_csv(output / "model_comparison.csv", index=False)
    return design, blocks[0], fits, predictions, metrics


def write_context_checks(states, test, predictions, kind, output):
    all_states = load(states, [2025], ["period", "clock", "margin", "change"])

    def group(df):
        late = (df.period == 4) & (df.clock <= 360)
        return np.select([late & (df.margin.abs() <= 5), late, df.margin.abs() >= 15],
                         ["last 6 min, within 5", "last 6 min, wider margin", "earlier, 15+ margin"],
                         default="earlier, within 14")

    test_groups = group(test)
    counts = pd.Series(group(all_states)).value_counts()
    checks = []
    for name, count in counts.items():
        part = test_groups == name
        checks.append(dict(situation=name, possible_minutes=int(count), stable_minutes=int(part.sum()),
                           stable_share=float(part.sum() / count),
                           situation_rmse=rmse(test.change[part], predictions["situation"][part]),
                           selected_rmse=rmse(test.change[part], predictions[kind][part])))
    pd.DataFrame(checks).to_csv(output / "context_checks.csv", index=False)


def export_cases(test, train, design, blocks, fit, curve, kind, alpha, residuals,
                 global_support):
    chosen = choose_scenarios(test, design.vocabulary)
    scenarios, cards = scenario_inputs(chosen)
    if scenarios.empty:
        return []
    features = matrix(design.blocks(scenarios), kind)
    x = matrix(blocks, kind)
    # Each draw refits the selected margin model to a whole-game bootstrap.
    _, game = np.unique(train.game.to_numpy(dtype=str), return_inverse=True)
    groups = int(max(game)) + 1
    rng = np.random.default_rng(43)
    estimates = []
    for _ in range(500):
        weights = np.bincount(rng.integers(groups, size=groups), minlength=groups)[game]
        pred = fit_margin(x, train.change, alpha, weights).predict(features)
        wp = expected_win(curve, scenarios, pred, residuals)
        estimates.append(100 * (wp[::2] - wp[1::2]))
    shifts = fit.predict(features)
    wp = expected_win(curve, scenarios, shifts, residuals)
    for i, card in enumerate(cards):
        sign = 1 if card["venue"] == "home" else -1
        gap = float(sign * 100 * (wp[2*i] - wp[2*i+1]))
        lower, upper = np.quantile(sign*np.array(estimates)[:, i], [.025, .975])
        card["first_minus_second_wp_pp"] = gap
        card["interval_95_pp"] = [float(lower), float(upper)]
        card["first_minus_second_expected_points"] = float(sign * (shifts[2*i] - shifts[2*i+1]))
        card["recommendation"] = None
        if global_support and gap > 0 and lower > 0:
            card["recommendation"] = card["reserves"][0]
        if global_support and gap < 0 and upper < 0:
            card["recommendation"] = card["reserves"][1]
    return cards


def write_report(output, report, cards):
    win = report["win_probability"]
    inventory = report["inventory_totals"]
    rows = report["model_comparison"]
    lower, upper = report["test_mse_improvement_interval"]
    lines = [
        "# BenchBridge analysis results", "",
        f"The 24 supplied files contain {inventory['source_rows']:,} event rows and "
        f"{inventory['source_games']:,} game records. Of {inventory['regular_games']:,} "
        f"regular-season games, {inventory['usable_games']:,} contributed minute states. "
        f"{inventory['stable_minutes']:,} of {inventory['minute_states']:,} regulation minutes "
        "had a valid, unchanged lineup throughout.", "",
        "## Predictive validation", "",
        f"Model selection used {report['validation_minutes']:,} stable minutes in 2024–25. "
        f"The final test used {report['test_minutes']:,} minutes in {report['test_games']:,} "
        "games in 2025–26. Lower error is better.", "",
        "| One-minute scoring model | Validation RMSE | Test RMSE | Test MAE |",
        "|---|---:|---:|---:|",
        *[f"| {r['model']} | {r['validation_rmse']:.5f} | {r['test_rmse']:.5f} | "
          f"{r['test_mae']:.5f} |" for r in rows], "",
        f"Validation selected **{report['selected_model']}**. Its reduction in test mean squared "
        f"error relative to the situation-only model was {report['test_mse_improvement']:.5f} "
        f"(whole-game bootstrap 95% interval {lower:.5f} to {upper:.5f}).", "",
        f"Restricting the same test to {report['bench_test_minutes']:,} minutes with at least "
        f"one game-specific reserve on court gave a mean squared error reduction of "
        f"{report['bench_mse_improvement']:.5f} (game-bootstrap interval "
        f"{report['bench_improvement_interval'][0]:.5f} to "
        f"{report['bench_improvement_interval'][1]:.5f}).", "",
        f"The score-and-clock win curve had Brier score {win['brier']:.4f} against "
        f"{win['home_prior_brier']:.4f} for a constant home-win forecast on {win['test_states']:,} "
        f"held-out states. Ten-bin weighted absolute calibration error was "
        f"{100*win['calibration_error']:.2f} percentage points.", "",
        "## Decision-tool inputs", "",
        f"The support screen found {report['teams_with_cases']} teams with replay comparisons. "
        f"Across {report['scenario_count']} real or hypothetical scenarios, "
        f"{report['recommendation_count']} met both the league validation and pairwise "
        "uncertainty rules. The presets reuse the same comparison and are correlated.", "",
        "Each record in scenarios.json fixes both lineups except for the named reserve. "
        "A positive gap favors the first reserve. An empty recommendation means the evidence "
        "does not clear the decision rule. See the repository methodology for selection, "
        "coverage limits and the definition of the interval.", "",
    ]
    if cards:
        lines.extend(["## Tied with four minutes left", "",
                      "These fourth-quarter presets are hypothetical. The support counts cover earlier "
                      "minutes with the same four teammates and resting starter across game situations. "
                      "A positive gap favors the first reserve.", "",
                      "| Team | Starter resting | First / second | Prior games | Gap (pp) | "
                      "95% interval (pp) | Model choice |", "|---|---|---|---|---:|---|---|"])
        for c in cards:
            if c["preset"] != "Tied":
                continue
            a, b = c["reserves"]
            lo, hi = c["interval_95_pp"]
            lines.append(f"| {c['team']} | {c['starter_resting']} | {a} / {b} | "
                         f"{c['support'][a]['games']} / {c['support'][b]['games']} | "
                         f"{c['first_minus_second_wp_pp']:+.2f} | {lo:+.2f} to {hi:+.2f} | "
                         f"{c['recommendation'] or 'No clear preference'} |")
        lines.append("")
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def analyze(states, output):
    output.mkdir(parents=True, exist_ok=True)
    curve, wp_results = evaluate_win(states, output)
    train = windows(states, range(2020, 2024))
    val = windows(states, [2024])
    selected, trials = tune(train, val)
    pd.DataFrame(trials).to_csv(output / "validation_trials.csv", index=False)
    kind = min(MODELS, key=lambda k: selected[k][0])
    noise = val.change.to_numpy() - selected[kind][2]
    residuals = np.quantile(noise, (np.arange(99) + .5) / 99)
    residuals -= residuals.mean()
    train = pd.concat([train, val], ignore_index=True)
    test = windows(states, [2025])
    design, blocks, fits, predictions, metrics = test_models(train, test, selected, output)
    write_context_checks(states, test, predictions, kind, output)
    advantage = ((test.change - predictions["situation"])**2
                 - (test.change - predictions[kind])**2)
    uncertainty = game_interval(advantage, test.game.to_numpy(dtype=str))
    bench = (test.home_five != test.home_starters) | (test.away_five != test.away_starters)
    bench_interval = game_interval(advantage[bench], test.game[bench].to_numpy(dtype=str))
    print("Scoring comparisons", metrics, flush=True)
    cards = export_cases(test, train, design, blocks, fits[kind], curve, kind, selected[kind][1],
                         residuals, min(uncertainty[0], bench_interval[0]) > 0 and kind != "situation")
    inventory = pd.read_csv(states / "inventory.csv")
    totals = inventory.drop(columns=["season", "columns"]).sum().astype(int).to_dict()
    report = dict(inventory_totals=totals, win_probability=wp_results, selected_model=kind,
                  validation_minutes=len(val), test_minutes=len(test), test_games=test.game.nunique(),
                  model_comparison=metrics, test_mse_improvement=float(advantage.mean()),
                  test_mse_improvement_interval=uncertainty, bench_test_minutes=int(bench.sum()),
                  bench_mse_improvement=float(advantage[bench].mean()),
                  bench_improvement_interval=bench_interval, teams_with_cases=len(cards)//4,
                  scenario_count=len(cards), recommendation_count=sum(bool(c["recommendation"]) for c in cards))
    for name, data in [("validation", report), ("scenarios", cards)]:
        (output / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    write_report(output, report, cards)
    print((output / "REPORT.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path, default=Path("build/audited"))
    ap.add_argument("--output", type=Path, default=Path("build/results"))
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        analyze(args.states, args.output)
