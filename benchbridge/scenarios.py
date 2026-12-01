"""Find supported reserve comparisons without selecting on outcomes or predicted advantage."""

from collections import defaultdict

import numpy as np
import pandas as pd

from .model import person, time_left


def configurations(row, side):
    five = set(getattr(row, side + "_five").split("|"))
    starters = set(getattr(row, side + "_starters").split("|"))
    for rest in sorted(starters - five):
        for reserve in sorted(five - starters):
            four = tuple(sorted(five - {reserve}))
            yield (getattr(row, side), rest, four), reserve


def choose_scenarios(windows, vocabulary):
    support = defaultdict(lambda: defaultdict(lambda: [0, set()]))
    best = {}
    chronological = windows.sort_values(["date", "game", "period", "clock"],
                                        ascending=[True, True, True, False])
    for game, frame in chronological.groupby("game", sort=False):
        for side in ("home", "away"):
            appearances = {p for lineup in frame[side + "_five"].unique() for p in lineup.split("|")}
            available = appearances - set(frame[side + "_starters"].iat[0].split("|"))
            exposures = []
            for row in frame.itertuples():
                for key, observed in configurations(row, side):
                    exposures.append((key, observed))
                    pool = support.get(key, {})
                    if observed not in pool or (row.period == 4 and row.clock <= 60):
                        continue
                    team, rest, four = key
                    for other in sorted((pool.keys() & available) - {observed}):
                        pair = tuple(sorted((observed, other)))
                        if any(person(p) not in vocabulary for p in pair):
                            continue
                        samples = {p: {"games": len(pool[p][1]), "minutes": pool[p][0]} for p in pair}
                        rank = (min(s["games"] for s in samples.values()),
                                min(s["minutes"] for s in samples.values()), -abs(row.margin))
                        if rank[0] >= 5 and rank[1] >= 12 and (team not in best or rank > best[team][0]):
                            best[team] = rank, row, side, rest, four, pair, samples
            # Exposures from the replay game cannot count towards its own support.
            for key, player in exposures:
                support[key][player][0] += 1
                support[key][player][1].add(game)
    return [best[k][1:] for k in sorted(best)]


def scenario_inputs(selections):
    records, contexts = [], []
    for row, side, rest, four, pair, samples in selections:
        opponent = "away" if side == "home" else "home"
        sign = 1 if side == "home" else -1
        metadata = dict(team=getattr(row, side), venue=side, opponent=getattr(row, opponent),
                        opponent_five=getattr(row, opponent + "_five").split("|"),
                        starter_resting=rest, teammates=list(four), reserves=list(pair),
                        support=samples, source_game=row.game, date=row.date, pace=row.pace)
        for label, period, clock, lead in [
                ("Recorded situation", row.period, row.clock, sign * row.margin),
                ("Protect a lead", 4, 240, 6), ("Tied", 4, 240, 0), ("Chase a lead", 4, 240, -6)]:
            contexts.append(dict(**metadata, preset=label, period=int(period),
                                 clock=int(clock), lead=int(lead)))
            for player in pair:
                d = dict(period=period, clock=clock, margin=sign*lead, pace=row.pace,
                         home_five=row.home_five, away_five=row.away_five)
                d[side + "_five"] = "|".join(sorted((*four, player)))
                records.append(d)
    return pd.DataFrame(records), contexts


def expected_win(curve, df, shifts, residuals):
    """Average the end-of-minute win curve over validation-set scoring noise."""
    margins = df.margin.to_numpy()[:, None] + shifts[:, None] + residuals
    seconds = np.broadcast_to((time_left(df) - 60)[:, None], margins.shape)
    if (seconds <= 0).any():
        raise ValueError("Scenario translation requires positive regulation time after the minute")
    return curve.probability(margins.ravel(), seconds.ravel()).reshape(margins.shape).mean(axis=1)
