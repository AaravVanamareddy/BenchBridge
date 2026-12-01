"""Audit organizer CSVs and extract regulation minute states and stable-lineup outcomes."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


HOME = [f"h{i}" for i in range(1, 6)]
AWAY = [f"a{i}" for i in range(1, 6)]
COLS = ["game_id", "data_set", "date", "period", "remaining_time", "home_score",
        "away_score", "event_type", "team", "type", *HOME, *AWAY]
FIELDS = ["game", "date", "home", "away", "period", "clock", "margin", "win", "pace",
          "home_starters", "away_starters", "home_five", "away_five", "change"]


def read_games(path, columns, audit):
    tail = None
    for chunk in pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False,
                             chunksize=100_000, encoding="utf-8-sig"):
        audit["source_rows"] += len(chunk)
        if tail is not None:
            chunk = pd.concat([tail, chunk], ignore_index=True)
        last = chunk.game_id.iloc[-1]
        tail = chunk[chunk.game_id == last]
        yield from chunk[chunk.game_id != last].groupby("game_id", sort=False)
    if tail is not None:
        yield tail.game_id.iloc[0], tail


def infer_team(events, scores, team, named):
    if named:
        return named
    scoring = np.r_[False, np.diff(scores) > 0] & np.isin(events, ["shot", "free throw"])
    votes = Counter(t for t in team[scoring] if t)
    if not votes:
        return ""
    best, count = votes.most_common(1)[0]
    return best if count > sum(votes.values()) / 2 else ""


def cumulative_trips(events, types):
    offensive = np.isin(types, ["offensive", "rebound offensive", "offensive rebound"])
    trips = ((events == "shot").astype(float) + (events == "turnover")
             + 0.44 * (events == "free throw") - ((events == "rebound") & offensive))
    return np.cumsum(trips)


def extract(game, df, audit):
    audit["source_games"] += 1
    if not str(game).zfill(10).startswith("002"):
        audit["other_competition"] += 1
        return []
    audit["regular_games"] += 1
    events = df.event_type.to_numpy(dtype=str)
    period = pd.to_numeric(df.period, errors="coerce").to_numpy(dtype=float)
    hs = pd.to_numeric(df.home_score, errors="coerce").to_numpy(dtype=float)
    aws = pd.to_numeric(df.away_score, errors="coerce").to_numpy(dtype=float)
    clocks = df.remaining_time.to_numpy(dtype=str)
    if not (np.isfinite(period).all() and np.isfinite(hs).all() and np.isfinite(aws).all()):
        audit["invalid_numeric"] += 1
        return []
    try:
        hms = np.array([CLOCKS[c] for c in clocks])
    except KeyError:
        audit["invalid_clock"] += 1
        return []
    if (period[0] != 1 or hms[0] != 720 or period[-1] < 4 or hms[-1] != 0
            or hs[-1] == aws[-1] or hs[0] != 0 or aws[0] != 0
            or not np.array_equal(np.unique(period), np.arange(1, period[-1] + 1))
            or (np.diff(period) < 0).any()):
        audit["incomplete_game"] += 1
        return []
    if (np.diff(hs) < 0).any() or (np.diff(aws) < 0).any():
        audit["score_correction"] += 1
        return []
    team = df.team.to_numpy()
    home = infer_team(events, hs, team, df.home_team.iat[0] if "home_team" in df else "")
    away = infer_team(events, aws, team, df.away_team.iat[0] if "away_team" in df else "")
    if not home or not away or home == away:
        audit["unknown_teams"] += 1
        return []
    # Code names once per game. Sorting removes lineup-slot changes.
    raw = df[HOME + AWAY].to_numpy(dtype=object)
    ids, names = pd.factorize(raw.ravel())
    ids = ids.reshape(-1, 10)
    hline = np.sort(ids[:, :5], axis=1)
    aline = np.sort(ids[:, 5:], axis=1)
    all_ids = np.sort(ids, axis=1)
    valid = (np.diff(all_ids, axis=1) != 0).all(axis=1)
    if "" in names:
        valid &= (ids != list(names).index("")).all(axis=1)
    if not valid[0]:
        audit["invalid_opening_five"] += 1
        return []
    margin = hs - aws
    trips = cumulative_trips(events, df.type.to_numpy())
    changes = np.r_[False, (np.diff(hline, axis=0) != 0).any(axis=1)
                    | (np.diff(aline, axis=0) != 0).any(axis=1)]
    breaks = np.cumsum(changes | ~valid | (events == "substitution"))
    name_cache = {}

    def lineup(row):
        key = tuple(row)
        if key not in name_cache:
            name_cache[key] = "|".join(sorted(names[list(key)]))
        return name_cache[key]

    output = []
    date_text = df.date.iat[0]
    date = (datetime.strptime(date_text, "%m/%d/%Y").date().isoformat()
            if "/" in date_text else datetime.fromisoformat(date_text).date().isoformat())
    starter_h, starter_a = lineup(hline[0]), lineup(aline[0])
    for p in range(1, 5):
        indices = np.flatnonzero(period == p)
        t = 720 - hms[indices]
        if t[0] != 0 or t[-1] != 720 or (np.diff(t) < 0).any():
            audit["invalid_periods"] += 1
            continue
        edges = indices[np.searchsorted(t, np.arange(0, 721, 60), side="right") - 1]
        for m, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
            mins = 12 * (p - 1) + m
            pace = 24 * (trips[start] + 8) / (mins + 2)
            stable = valid[start] and breaks[start] == breaks[end]
            output.append((game, date, home, away, p, 720 - 60*m, int(margin[start]),
                           int(margin[-1] > 0), round(pace, 2), starter_h, starter_a,
                           lineup(hline[start]) if stable else "", lineup(aline[start]) if stable else "",
                           int(margin[end] - margin[start]) if stable else None))
    audit["usable_games"] += bool(output)
    return output


CLOCKS = {f"0:{n // 60:02}:{n % 60:02}": n for n in range(721)}


def prepare_season(task):
    path, output = task
    year = int(path.name[:4])
    header = pd.read_csv(path, nrows=0).columns
    columns = COLS + [c for c in ["home_team", "away_team"] if c in header]
    audit = Counter()
    labels = Counter()
    seen = set()
    records = []
    for game, frame in read_games(path, columns, audit):
        if game in seen:
            raise ValueError(f"Noncontiguous game {game} in {path}")
        seen.add(game)
        labels[frame.data_set.iat[0], game.zfill(10)[:3]] += 1
        records.extend(extract(game, frame, audit))
    states = pd.DataFrame(records, columns=FIELDS)
    states["season"] = year
    target = output / f"{year}.parquet"
    temporary = target.with_suffix(".partial")
    states.to_parquet(temporary, index=False)
    temporary.replace(target)
    record = dict(season=year, bytes=path.stat().st_size, columns=len(header),
                  minute_states=len(states), stable_minutes=int(states.change.count()), **audit)
    print(year, dict(audit), "stable minutes", states.change.count(), flush=True)
    return record, [dict(season=year, label=label, game_prefix=prefix, games=count)
                    for (label, prefix), count in sorted(labels.items())]


def prepare(data, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in data.rglob("*_combined_stats.csv") if f.is_file())
    if not files:
        raise ValueError(f"No season files under {data}")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(prepare_season, [(path, output) for path in files]))
    inventory = [row for row, _ in results]
    pd.DataFrame([label for _, labels in results for label in labels]).to_csv(
        output / "competition_labels.csv", index=False)
    pd.DataFrame(inventory).fillna(0).astype(int).to_csv(output / "inventory.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("build/audited"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    prepare(args.data, args.output, args.workers)
