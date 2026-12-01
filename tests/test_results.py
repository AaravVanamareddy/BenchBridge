"""Integration checks for regenerated local artifacts."""

import json
import unittest
from pathlib import Path

import pandas as pd


STATES = Path("build/audited")
RESULTS = Path("build/results")


@unittest.skipUnless((RESULTS / "scenarios.json").is_file(), "run the local analysis first")
class ResultChecks(unittest.TestCase):
    def test_source_inventory_and_final_year_partition(self):
        audit = pd.read_csv(STATES / "inventory.csv")
        self.assertEqual(audit.season.tolist(), list(range(2002, 2026)))
        self.assertTrue((audit.regular_games + audit.other_competition == audit.source_games).all())
        test = pd.read_parquet(STATES / "2025.parquet")
        self.assertFalse(test.duplicated(["game", "period", "clock"]).any())
        self.assertEqual(test.change.count(), audit.iloc[-1].stable_minutes)
        self.assertTrue(test.date.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all())
        slices = pd.read_csv(RESULTS / "context_checks.csv")
        self.assertEqual(slices.stable_minutes.sum(), test.change.count())
        self.assertEqual(slices.possible_minutes.sum(), len(test))

    def test_case_support_recomputed_from_prior_games(self):
        cards = json.loads((RESULTS / "scenarios.json").read_text(encoding="utf-8"))
        self.assertTrue(cards, "No supported scenarios for the decision tool")
        states = pd.read_parquet(STATES / "2025.parquet").dropna(subset=["change"])
        for card in cards:
            self.assertEqual(len(set(card["teammates"] + card["reserves"])), 6)
            lo, hi = card["interval_95_pp"]
            self.assertLessEqual(lo, hi)
            if card["recommendation"]:
                self.assertTrue(lo > 0 or hi < 0)
                winner = card["reserves"][int(card["first_minus_second_wp_pp"] < 0)]
                self.assertEqual(winner, card["recommendation"])
            if card["preset"] != "Recorded situation":
                continue
            prior = states[states.date < card["date"]]
            for player in card["reserves"]:
                five = "|".join(sorted(card["teammates"] + [player]))
                match = []
                for side in ("home", "away"):
                    rows = prior[(prior[side] == card["team"]) & (prior[side + "_five"] == five)]
                    roles = rows[side + "_starters"].map(
                        lambda s: card["starter_resting"] in s.split("|") and player not in s.split("|"))
                    match.extend(rows.loc[roles.astype(bool), "game"])
                self.assertEqual(card["support"][player], {"games": len(set(match)), "minutes": len(match)})
