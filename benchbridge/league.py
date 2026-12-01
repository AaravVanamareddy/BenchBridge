"""Audit on-demand decisions at actual held-out substitution stoppages."""

from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .analyze import windows
from .bundle import write_json
from .compare import RotationEngine
from .model import fit_margin, game_interval, situation_features, time_left
from .prepare import AWAY, CLOCKS, HOME, cumulative_trips, read_games


def write_summary(output, summary, example):
    lines = [
        "# On-demand rotation analysis", "",
        "A coach supplies the outgoing starter, the four remaining teammates, the opposing five "
        "and the available reserves. Every candidate is compared over the same next game-clock minute. "
        "The output gives an ordered comparison, a shortlist and a single choice when supported.", "",
        f"Across {summary['teams']} teams, the 2025–26 audit identified "
        f"{summary['starter_exit_stoppages']:,} regulation stoppages involving a starter exit. "
        "The table covers single starter-to-reserve changes with a full minute available "
        "and at least one alternative reserve already seen that night. Close means within five "
        "points in the final six regulation minutes.", "",
        "| Held-out decision sample | Stoppages | One preferred reserve | Shorter shortlist, including single choices | Limited candidate history |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in ("all", "close"):
        v = summary[key]
        lines.append(f"| {key.title()} | {v['decisions']:,} | {v['model_preference']:,} | "
                     f"{v['shorter_shortlist']:,} | {v['limited_history']:,} |")
    lines += ["", "## Actual next-minute outcomes", "",
              "| Sample | Observable stable minutes with a modeled entrant | Situation RMSE | Lineup RMSE | MSE improvement (95% game bootstrap) |",
              "|---|---:|---:|---:|---|"]
    for key in ("all", "close"):
        v = summary[key]
        lo, hi = v["mse_improvement_interval"]
        lines.append(f"| {key.title()} | {v['stable_observed_minutes']:,} | {v['baseline_rmse']:.3f} | "
                     f"{v['lineup_rmse']:.3f} | {v['mse_improvement']:+.3f} ({lo:+.3f} to {hi:+.3f}) |")
    unclear = [key for key in ("all", "close") if
               summary[key]["mse_improvement_interval"][0] <= 0 <= summary[key]["mse_improvement_interval"][1]]
    if unclear:
        lines.extend(["", f"An improvement over the baseline is uncertain for {', '.join(unclear)} stoppages."])
    lines.extend(["", "Use the observed lineup to evaluate forecasts. The choices a coach passed over "
                  "have no observed outcome. Recommendation frequency measures coverage.", ""])
    if example:
        req, res = example["request"], example["result"]
        ranked = res["ranked_options"]
        lo, hi = res["top_two_interval_95_pp"]
        lines += ["## A close-game example", "",
                  f"{req['team']} on {req['as_of']}, Q{req['period']} {req['clock']//60}:{req['clock']%60:02d}, "
                  f"team margin {req['lead']:+d}. With {req['starter_resting']} leaving, the model favored "
                  f"{ranked[0]['player']} over {ranked[1]['player']} by "
                  f"{res['top_two_gap_pp']:.2f} percentage points (pair interval {lo:.2f} to {hi:.2f}). "
                  "This example was selected for illustration from supported close-game decisions. "
                  "The data cannot establish what the alternative substitution would have caused.", ""]
    lines += ["Team-level counts and errors are in team_coverage.csv. Use model_through_2025.json "
              "for 2025–26 replays. For planning after the supplied 2025–26 regular season use "
              "model_through_2026.json. The refit has no later labeled season for an independent test.", ""]
    (output / "LEAGUE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def game_decisions(frame, meta, counts):
    opening = [set(meta.home_starters.split("|")), set(meta.away_starters.split("|"))]
    teams = [meta.home, meta.away]
    players = frame[HOME + AWAY].to_numpy()
    first_seen = []
    for side_five in (players[:, :5], players[:, 5:]):
        names, positions = np.unique(side_five.ravel(), return_index=True)
        first_seen.append({p: pos // 5 for p, pos in zip(names, positions) if p})
    pnum = frame.period.to_numpy(dtype=int)
    clocks = frame.remaining_time.map(CLOCKS).to_numpy(dtype=int)
    events = frame.event_type.to_numpy()
    teams_on_row = frame.team.to_numpy()
    enters, exits = frame.entered.to_numpy(), frame.left.to_numpy()
    margin = frame.home_score.to_numpy(dtype=int) - frame.away_score.to_numpy(dtype=int)
    trips = cumulative_trips(events, frame.type.to_numpy())
    # Check every event inside each subsequent minute, including a substitution
    # which returns to the initial lineup during the same dead ball.
    canonical = np.column_stack([np.sort(players[:, :5], axis=1), np.sort(players[:, 5:], axis=1)])
    breaks = np.cumsum(np.r_[False, np.any(canonical[1:] != canonical[:-1], axis=1)] |
                       (events == "substitution"))
    for period in range(1, 5):
        ix = np.flatnonzero(pnum == period)
        t = 720 - clocks[ix]
        if not len(ix) or t[0] != 0 or t[-1] != 720 or np.any(np.diff(t) < 0):
            continue
        boundaries = np.r_[0, np.flatnonzero(np.diff(t)) + 1, len(t)]
        for low, high in zip(boundaries[:-1], boundaries[1:]):
            group = ix[low:high]
            end = group[-1]
            if not np.any(events[group] == "substitution"):
                continue
            fives = [set(players[end, :5]), set(players[end, 5:])]
            valid = "" not in fives[0] | fives[1] and len(fives[0] | fives[1]) == 10
            clock = int(clocks[end])
            for side, team in enumerate(teams):
                changes = group[(events[group] == "substitution") & (teams_on_row[group] == team)]
                left = {p for p in exits[changes] if p}
                joined = {p for p in enters[changes] if p}
                if not left & opening[side]:
                    continue
                audit = counts[team]
                audit["starter_exit_stoppages"] += 1
                if len(left) != 1 or len(joined) != 1 or joined & opening[side]:
                    audit["other_rotation_changes"] += 1
                    continue
                if not valid or not joined <= fives[side] or left & fives[side]:
                    audit["unclear_lineup"] += 1
                    continue
                if clock < 60 or (period == 4 and clock == 60):
                    audit["outside_horizon"] += 1
                    continue
                reserve = next(iter(joined))
                before = {p for p, idx in first_seen[side].items() if idx < group[0]}
                choices = sorted((before - opening[side] - fives[side]) | joined)
                if len(choices) < 2:
                    audit["no_observed_alternative"] += 1
                    continue
                elapsed_minutes = (12 * (period - 1)) + t[low] / 60
                sign = 1 if side == 0 else -1
                request = dict(team=team, as_of=meta.date, venue=("home", "away")[side],
                               starter_resting=next(iter(left)), teammates=sorted(fives[side] - joined),
                               opponent_five=sorted(fives[1 - side]), reserves=choices, period=period,
                               clock=clock, lead=int(sign * margin[end]),
                               pace=round(24 * (trips[end] + 8) / (elapsed_minutes + 2), 2))
                finish = ix[np.searchsorted(t, t[low] + 60, side="right") - 1]
                outcome = int(sign*(margin[finish] - margin[end])) if breaks[end] == breaks[finish] else None
                yield request, reserve, outcome


def audit_league(states=Path("build/audited"), output=Path("build/results"), data=Path("data")):
    engine = RotationEngine.load(output / "model_through_2025.json")
    train = windows(states, range(2020, 2025))
    base = fit_margin(situation_features(train.margin, time_left(train), train.pace), train.change, 1.)
    heldout = pd.read_parquet(states / "2025.parquet").drop_duplicates("game")
    games = {r.game: r for r in heldout.itertuples()}
    file, = [p for p in data.rglob("2025-2026_combined_stats.csv") if p.is_file()]
    cols = ["game_id", "period", "remaining_time", "home_score", "away_score", "team",
            "event_type", "type", "entered", "left", *HOME, *AWAY]
    counts = defaultdict(Counter)
    samples, examples = [], {}
    pressure_example = None
    for game, frame in read_games(file, cols, Counter()):
        if game not in games:
            continue
        for request, actual, outcome in game_decisions(frame, games[game], counts):
            team = request["team"]
            result = engine.compare(request, intervals=False)
            observed = next(r for r in result["ranked_options"] if r["player"] == actual)
            sign = 1 if request["venue"] == "home" else -1
            secs = 720 * (4 - request["period"]) + request["clock"]
            features = situation_features(sign * request["lead"], secs, request["pace"])[0]
            pred = observed["expected_team_net_points"]
            baseline = float(sign * (features @ base.coef_ + base.intercept_))
            close = request["period"] == 4 and request["clock"] <= 360 and abs(request["lead"]) <= 5
            samples.append(dict(team=team, game=game, close=close, status=result["status"],
                                options=len(request["reserves"]), outcome=outcome,
                                actual_prediction=pred, baseline=baseline,
                                narrowed=len(result["shortlist"]) < len(request["reserves"]),
                                pooled_context=bool(result["unmodeled_on_court"])))
            if close and result["recommendation"] and pressure_example is None and not result["unmodeled_on_court"]:
                pressure_example = dict(game=game, request=request, result=engine.compare(request))
            # Prefer a close, multi-option game with modeled players. Selection ignores scores
            # after the stoppage, which player was chosen and the estimated advantage.
            priority = (result["status"] != "limited_history", close, len(request["reserves"]) >= 3)
            if team not in examples or priority > examples[team][0]:
                examples[team] = priority, request, game

    sample = pd.DataFrame(samples)
    def summarize(s):
        obs = s.dropna(subset=["outcome", "actual_prediction"])
        loss0 = (obs.outcome - obs.baseline)**2
        loss1 = (obs.outcome - obs.actual_prediction)**2
        numeric = dict(decisions=len(s), games=s.game.nunique(),
                       model_preference=int(s.status.eq("model_preference").sum()),
                       no_clear_preference=int(s.status.eq("no_clear_preference").sum()),
                       limited_history=int(s.status.eq("limited_history").sum()),
                       shorter_shortlist=int(s.narrowed.sum()), pooled_context=int(s.pooled_context.sum()),
                       stable_observed_minutes=len(obs))
        if len(obs):
            numeric.update(baseline_rmse=float(np.sqrt(loss0.mean())), lineup_rmse=float(np.sqrt(loss1.mean())),
                           mse_improvement=float((loss0-loss1).mean()))
        return numeric

    table = []
    for team, part in sample.groupby("team"):
        detail = summarize(part)
        counts_team = counts[team]
        table.append(dict(team=team, **counts_team, **detail,
                          close_decisions=int(part.close.sum()),
                          close_preferences=int((part.close & part.status.eq("model_preference")).sum()),
                          close_shortlists=int((part.close & part.narrowed).sum())))
    pd.DataFrame(table).fillna(0).to_csv(output / "team_coverage.csv", index=False)
    summary = dict(teams=len(table), starter_exit_stoppages=sum(c["starter_exit_stoppages"] for c in counts.values()))
    for key, part in [("all", sample), ("close", sample[sample.close])]:
        summary[key] = summarize(part)
        obs = part.dropna(subset=["outcome", "actual_prediction"])
        delta = (obs.outcome - obs.baseline)**2 - (obs.outcome - obs.actual_prediction)**2
        summary[key]["mse_improvement_interval"] = game_interval(delta, obs.game.to_numpy(dtype=str))
    write_json(output / "league_validation.json", summary)
    presets = {team: dict(game=game, request=req, result=engine.compare(req))
               for team, (_, req, game) in sorted(examples.items())}
    write_json(output / "team_examples.json", presets)
    write_json(output / "pressure_example.json", pressure_example)
    example = dict(presets["BOS"]["request"])
    del example["as_of"]
    write_json(output / "example_request.json", example)
    write_summary(output, summary, pressure_example)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    audit_league()
