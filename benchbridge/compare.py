"""Score a coach-supplied substitution request using a portable model snapshot."""

import argparse
from datetime import date
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .model import person, situation_features


def number(value, name, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if integer and int(value) != value:
        raise ValueError(f"{name} must be an integer")
    return value


class RotationEngine:
    def __init__(self, snapshot):
        if snapshot["version"] != 1:
            raise ValueError("Unsupported model snapshot")
        self.data = snapshot
        self.coef = np.asarray(snapshot["parameters"])
        self.draws = np.asarray(snapshot["bootstrap"])
        self.noise = np.asarray(snapshot["residuals"])
        self.columns = {p: 7 + i for p, i in snapshot["players"].items()}

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    @lru_cache(maxsize=4096)
    def simultaneous_width(self, columns):
        # Every pairwise estimation error is bounded by the range across the field.
        error = self.draws[:, columns] - self.coef[list(columns)]
        return float(np.quantile(np.ptp(error, axis=1), .95))

    def win(self, home_margin, seconds_after):
        a, b, c = self.data["win_coefficients"]
        mins = seconds_after / 60
        slope = (a + c / (1 + mins / 5)) / np.sqrt(mins + .45)
        offset = self.data["win_intercept"] + b * np.sqrt(mins / 48)
        return expit(slope * (np.asarray(home_margin)[..., None] + self.noise) + offset).mean(axis=-1)

    def compare(self, request, *, intervals=True):
        """A JSON-compatible result. Inputs describe players the coach confirms are available."""
        team, venue = request["team"], request["venue"]
        if team not in self.data["historical_rosters"] or venue not in ("home", "away"):
            raise ValueError("Choose a supported team and a home or away venue")
        if request.get("as_of") and date.fromisoformat(request["as_of"]) <= date.fromisoformat(self.data["trained_through"]):
            raise ValueError("Use a snapshot trained strictly before this scenario date")
        period = number(request["period"], "period", True)
        clock = number(request["clock"], "seconds remaining in the quarter", True)
        lead = number(request["lead"], "team score margin", True)
        if not 1 <= period <= 4 or not 60 <= clock <= 720 or (period == 4 and clock == 60):
            raise ValueError("A full regulation minute must remain in the quarter and end before the final buzzer")
        pace = number(request.get("pace", self.data["default_pace"]), "pace")
        if pace <= 0:
            raise ValueError("Pace must be positive")
        four, opponents, options = (request[k] for k in ("teammates", "opponent_five", "reserves"))
        if not all(isinstance(names, (list, tuple)) for names in (four, opponents, options)):
            raise ValueError("Lineups and reserves must be lists")
        if len(four) != 4 or len(opponents) != 5 or not options:
            raise ValueError("Supply four teammates, five opponents and at least one available reserve")
        names = [request["starter_resting"], *four, *opponents, *options]
        if any(not isinstance(n, str) or not person(n) for n in names):
            raise ValueError("Every player needs a name")
        if len({person(n) for n in names}) != len(names):
            raise ValueError("Players must be distinct across the court, resting starter and bench")

        sign = 1 if venue == "home" else -1
        seconds = (4 - period) * 720 + clock
        factors = np.r_[1., situation_features(sign * lead, seconds, pace)[0]]
        def cols(names):
            return [self.columns[person(n)] for n in names if person(n) in self.columns]
        own, opp = cols(four), cols(opponents)
        common = self.coef[:7] @ factors + sign * (self.coef[own].sum() - self.coef[opp].sum())
        missing = [p for p in [*four, *opponents] if person(p) not in self.columns]
        rows = []
        for name in options:
            pid = person(name)
            counts = self.data["history"].get(pid, [0, 0])
            key = "|".join(sorted(person(n) for n in [*four, name]))
            exact = self.data["team_fives"][team].get(key, [0, 0])
            row = dict(player=name, training_minutes=counts[0], training_games=counts[1],
                       same_five_minutes=exact[0], same_five_games=exact[1],
                       expected_team_net_points=None, gap_behind_first_pp=None)
            if pid in self.columns:
                row["expected_team_net_points"] = float(sign * common + self.coef[self.columns[pid]])
            rows.append(row)
        rows.sort(key=lambda r: (r["expected_team_net_points"] is None,
                                 -(r["expected_team_net_points"] or 0), person(r["player"])))
        known = [r for r in rows if r["expected_team_net_points"] is not None]
        gap = interval = pick = None
        if known:
            net = np.array([r["expected_team_net_points"] for r in known])
            wp = self.win(sign * (lead + net), seconds - 60)
            for r, diff in zip(known, 100 * sign * (wp[0] - wp)):
                r["gap_behind_first_pp"] = float(diff)
        if len(known) >= 2:
            gap = known[1]["gap_behind_first_pp"]
            best, second = cols([r["player"] for r in known[:2]])
            if intervals:
                common_draw = (self.draws[:, :7] @ factors +
                               sign * (self.draws[:, own].sum(axis=1) - self.draws[:, opp].sum(axis=1)))
                end = sign * lead + common_draw[:, None] + sign * self.draws[:, [best, second]]
                win = self.win(end, seconds - 60)
                interval = np.quantile(100 * sign * (win[:, 0] - win[:, 1]), [.025, .975]).tolist()
        experienced = [r for r in known if r["training_games"] >= 5 and r["training_minutes"] >= 12]
        eligible = {r["player"] for r in experienced}
        shortlist = [r["player"] for r in rows]
        supported_pick = None
        if len(experienced) >= 2 and self.data["league_gate"]:
            width = self.simultaneous_width(tuple(sorted(cols(eligible))))
            first = experienced[0]["expected_team_net_points"]
            retained = [r["player"] for r in experienced if first - r["expected_team_net_points"] <= width]
            shortlist = retained + [r["player"] for r in rows if r["player"] not in eligible]
            if len(retained) == 1:
                supported_pick = retained[0]
        if len(options) == 1:
            status = "only_available_option"
        elif len(eligible) < len(options):
            status = "limited_history"
        elif not self.data["league_gate"]:
            status = "league_validation_inconclusive"
        else:
            if supported_pick and gap > 0:
                status, pick = "model_preference", supported_pick
            else:
                status = "no_clear_preference"
        return dict(status=status, recommendation=pick, shortlist=shortlist,
                    preference_among_experienced=supported_pick, ranked_options=rows,
                    top_two_gap_pp=gap, top_two_interval_95_pp=interval, unmodeled_on_court=missing,
                    trained_through=self.data["trained_through"], pace_used=pace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("--model", type=Path, default=Path("build/results/model_through_2026.json"))
    args = parser.parse_args()
    result = RotationEngine.load(args.model).compare(json.loads(args.request.read_text(encoding="utf-8")))
    print(json.dumps(result, indent=2, allow_nan=False))
