import json
from pathlib import Path
import unittest
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd

from benchbridge.compare import RotationEngine
from benchbridge.league import game_decisions
from benchbridge.prepare import AWAY, HOME


ROOT = Path("build/results")


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


class StoppageReplay(unittest.TestCase):
    def test_bench_pool_uses_only_information_at_stoppage(self):
        rows = []
        for clock, home, event, entered, left, score in [
                ("12:00", "ABCDE", "start of period", "", "", 0),
                ("11:00", "MBCDE", "substitution", "M", "A", 0),
                ("10:00", "ABCDE", "substitution", "A", "M", 0),
                ("09:00", "ABPDE", "substitution", "P", "C", 0),
                ("08:10", "ABPDE", "shot", "", "", 2),
                ("07:00", "ABHDE", "substitution", "H", "P", 2),
                ("00:00", "ABHDE", "end of period", "", "", 2)]:
            rows.append(dict(**dict(zip(HOME+AWAY, home+"VWXYZ")), period=1,
                             remaining_time="0:"+clock, event_type=event, entered=entered,
                             left=left, type="", team="H", home_score=score, away_score=0))
        meta = SimpleNamespace(home="H", away="V", date="2026-02-20",
                               home_starters="A|B|C|D|E", away_starters="V|W|X|Y|Z")
        cases = list(game_decisions(pd.DataFrame(rows), meta, defaultdict(Counter)))
        self.assertEqual(len(cases), 1)
        request, entrant, outcome = cases[0]
        self.assertEqual((request["reserves"], entrant, outcome), (["M", "P"], "P", 2))


@unittest.skipUnless((ROOT / "model_through_2026.json").exists(), "generate model snapshots first")
class CoachComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay = RotationEngine.load(ROOT / "model_through_2025.json")
        cls.live = RotationEngine.load(ROOT / "model_through_2026.json")
        cls.card = read("scenarios.json")[-2]
        cls.request = {k: cls.card[k] for k in ("team", "venue", "teammates", "opponent_five",
                       "starter_resting", "reserves", "period", "clock", "lead", "pace")}

    def test_matches_all_archived_pair_predictions_and_intervals(self):
        for card in read("scenarios.json"):
            result = self.replay.compare(card)
            sign = 1 if result["ranked_options"][0]["player"] == card["reserves"][0] else -1
            self.assertAlmostEqual(sign * result["top_two_gap_pp"], card["first_minus_second_wp_pp"], places=6)
            lo, hi = result["top_two_interval_95_pp"]
            np.testing.assert_allclose([lo, hi] if sign == 1 else [-hi, -lo],
                                       card["interval_95_pp"], atol=1e-6)

    def test_partial_unknown_candidate_and_partial_context(self):
        r = dict(self.request, reserves=[*self.request["reserves"], "New Reserve"])
        result = self.replay.compare(r)
        self.assertEqual(result["status"], "limited_history")
        self.assertIn("New Reserve", result["shortlist"])
        self.assertIsNone(result["ranked_options"][-1]["expected_team_net_points"])
        self.assertIsNone(result["recommendation"])
        r = dict(self.request, opponent_five=["New Opponent", *self.request["opponent_five"][1:]])
        with_new = self.replay.compare(r)
        self.assertIn("New Opponent", with_new["unmodeled_on_court"])
        self.assertEqual(with_new["shortlist"], self.replay.compare(self.request)["shortlist"])

    def test_request_errors_and_single_option(self):
        r = self.request
        for overlay in (dict(clock=59), dict(period=4, clock=60), dict(period=5), dict(pace=-5),
                        dict(as_of=self.live.data["trained_through"]), dict(lead=float("nan")),
                        dict(reserves=[r["teammates"][0]]), dict(reserves=[])):
            with self.assertRaises(ValueError):
                self.live.compare(dict(r, **overlay))
        single = self.live.compare(dict(r, reserves=r["reserves"][:1]))
        self.assertEqual(single["status"], "only_available_option")
        self.assertIsNone(single["top_two_gap_pp"])

    @unittest.skipUnless((ROOT / "team_examples.json").exists(), "run league audit first")
    def test_all_teams_custom_inputs_both_snapshots(self):
        examples = read("team_examples.json")
        self.assertEqual(len(examples), 30)
        self.assertEqual(set(examples), set(self.live.data["historical_rosters"]))
        for item in examples.values():
            r = dict(item["request"])
            actual = self.replay.compare(r)
            self.assertEqual(actual, item["result"])
            del r["as_of"]
            prospective = self.live.compare(r)
            self.assertEqual(len(prospective["ranked_options"]), len(r["reserves"]))
            self.assertTrue(set(prospective["shortlist"]) <= set(r["reserves"]))
            if prospective["recommendation"]:
                self.assertEqual(prospective["shortlist"], [prospective["recommendation"]])
            r["reserves"] = list(reversed(r["reserves"]))
            self.assertEqual(self.live.compare(r), prospective)

    @unittest.skipUnless((ROOT / "league_validation.json").exists(), "run league audit first")
    def test_league_denominators(self):
        coverage = pd.read_csv(ROOT / "team_coverage.csv")
        self.assertEqual(len(coverage), 30)
        s = read("league_validation.json")["all"]
        split = ["other_rotation_changes", "unclear_lineup", "outside_horizon",
                 "no_observed_alternative", "decisions"]
        self.assertTrue(coverage.reindex(columns=split, fill_value=0).sum(axis=1)
                        .eq(coverage.starter_exit_stoppages).all())
        self.assertEqual(coverage.decisions.sum(), s["decisions"])
        self.assertTrue((coverage.model_preference + coverage.no_clear_preference
                         + coverage.limited_history).eq(coverage.decisions).all())
