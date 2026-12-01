import unittest
from collections import Counter

import numpy as np
import pandas as pd

from benchbridge.model import game_interval, person
from benchbridge.prepare import AWAY, FIELDS, HOME, extract
from benchbridge.scenarios import expected_win, scenario_inputs


def fixture(split=False):
    home = list("ABCDE")
    away = list("VWXYZ")
    rows = []

    def play(p, t, score, event, five):
        rows.append(dict(game_id="g", data_set="Regular Season", date="2025-01-01", team="H",
                         home_team="H", away_team="A", period=p, remaining_time=t,
                         home_score=score, away_score=0, event_type=event, type="",
                         **dict(zip(HOME + AWAY, five + away))))

    play(1, "0:12:00", 0, "start of period", home)
    play(1, "0:11:05", 2, "shot", home)
    if split:
        play(1, "0:10:30", 2, "substitution", ["", *home[1:]])
    bench = ["F", *home[1:]]
    play(1, "0:10:30", 2, "substitution", bench)
    play(1, "0:09:05", 5, "shot", bench)
    play(1, "0:00:00", 5, "end of period", bench)
    for p in (2, 3, 4):
        play(p, "0:12:00", 5, "start of period", bench)
        play(p, "0:00:00", 5, "end of period", bench)
    return pd.DataFrame(rows)


class AnalysisTests(unittest.TestCase):
    def test_same_clock_sub_formats_and_minute_attribution(self):
        for split in (True, False):
            states = pd.DataFrame(extract("0020000001", fixture(split), Counter()), columns=FIELDS)
            self.assertEqual(len(states), 48)
            self.assertEqual(states.change.iat[0], 2)
            self.assertTrue(pd.isna(states.change.iat[1]))
            self.assertEqual(states.change.iat[2], 3)
            self.assertEqual(states.home_starters.iat[2], "A|B|C|D|E")
            self.assertEqual(states.home_five.iat[2], "B|C|D|E|F")
            self.assertEqual(states.margin.iat[2], 2)

    def test_incomplete_game_and_score_revision(self):
        frame = fixture()
        self.assertFalse(extract("0020000001", frame.iloc[:-1], Counter()))
        frame.loc[3, "home_score"] = 1
        self.assertFalse(extract("0020000001", frame, Counter()))

    def test_boundary_swap_plays_following_minute(self):
        frame = fixture()
        frame.loc[2, "remaining_time"] = "0:11:00"
        states = pd.DataFrame(extract("0020000001", frame, Counter()), columns=FIELDS)
        self.assertTrue(pd.isna(states.change.iat[0]))
        self.assertEqual(states.home_five.iat[1], "B|C|D|E|F")

    def test_name_spelling_and_cluster_identity(self):
        self.assertEqual(person("O.G. Anunoby"), person("OG Anunoby"))
        self.assertEqual(game_interval([0., 0., 0.], ["a", "a", "b"]), [0., 0.])

    def test_away_side_replay_preserves_opponent_and_flips_lead(self):
        row = pd.DataFrame(extract("0020000001", fixture(), Counter()), columns=FIELDS).iloc[0]
        inp, cards = scenario_inputs([(row, "away", "Z", tuple("VWXY"), ("P", "Q"), {})])
        self.assertEqual(inp.iloc[2].margin, -6)
        self.assertTrue(inp.home_five.eq(row.home_five).all())
        self.assertEqual(cards[1]["lead"], 6)
        self.assertEqual(inp.iloc[2].away_five, "P|V|W|X|Y")

    def test_no_win_translation_at_final_buzzer(self):
        df = pd.DataFrame(dict(period=[4], clock=[60], margin=[0]))
        with self.assertRaises(ValueError):
            expected_win(None, df, np.zeros(1), np.zeros(1))

    def test_competition_id_and_mixed_dates(self):
        frame = fixture()
        frame["date"] = "1/5/2026"
        frame["data_set"] = "NBA 2025 In-Season Tournament"
        accepted = pd.DataFrame(extract("0022500001", frame, Counter()), columns=FIELDS)
        self.assertEqual(accepted.date.iat[0], "2026-01-05")
        for game in ["0062500001", "0052500001"]:
            self.assertFalse(extract(game, frame, Counter()))


if __name__ == "__main__":
    unittest.main()
