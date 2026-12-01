"""Chronological model selection for stable regulation minutes."""

from functools import lru_cache
import re
import unicodedata

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression, Ridge


@lru_cache(maxsize=None)
def person(name):
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub("[^a-z0-9]", "", plain.lower())


def time_left(df):
    return (4 - df.period.to_numpy()) * 720 + df.clock.to_numpy()


def situation_features(margin, seconds, game_pace):
    lead = np.clip(np.asarray(margin) / 10, -2, 2)
    pace = np.clip((np.asarray(game_pace) - 100) / 15, -2, 2)
    late = 1 - np.asarray(seconds) / 2880
    close_late = late * np.exp(-np.abs(lead))
    return np.column_stack([lead, late, lead * late, pace, close_late, lead * close_late])


class WinCurve:
    def __init__(self):
        self.model = LogisticRegression(C=1, max_iter=200)

    @staticmethod
    def features(margin, seconds):
        minutes = np.asarray(seconds) / 60
        scaled = np.asarray(margin) / np.sqrt(minutes + 0.45)
        return np.column_stack([scaled, np.sqrt(minutes / 48), scaled / (1 + minutes / 5)])

    def fit(self, df):
        self.model.fit(self.features(df.margin, time_left(df)), df.win)
        return self

    def probability(self, margin, seconds):
        return self.model.predict_proba(self.features(margin, seconds))[:, 1]


class RotationDesign:
    def __init__(self, df):
        lineups = set(df.home_five) | set(df.away_five)
        players = sorted({person(p) for lineup in lineups for p in lineup.split("|")})
        self.vocabulary = {p: index for index, p in enumerate(players)}

    def side(self, lineups):
        unique, index = np.unique(lineups.to_numpy(dtype=str), return_inverse=True)
        rr, cc = [], []
        for i, names in enumerate(unique):
            for name in names.split("|"):
                col = self.vocabulary.get(person(name))
                if col is not None:
                    rr.append(i)
                    cc.append(col)
        base = sparse.csr_matrix((np.ones(len(rr)), (rr, cc)),
                                 shape=(len(unique), len(self.vocabulary)))
        return base[index]

    def blocks(self, df):
        h, a = self.side(df.home_five), self.side(df.away_five)
        factors = situation_features(df.margin, time_left(df), df.pace)
        lead, pace, close_late = factors[:, 0], factors[:, 3], factors[:, 4]
        context = sparse.csr_matrix(factors)
        players = h - a
        # Opposite teams experience opposite leads, but share clock and pace.
        interactions = sparse.hstack([
            (h + a).multiply(lead[:, None]), players.multiply(pace[:, None]),
            players.multiply(close_late[:, None]),
        ], format="csr")
        return context, players, interactions


MODELS = ("situation", "lineups", "lineups_and_interactions")


def matrix(blocks, kind):
    n = MODELS.index(kind) + 1
    return sparse.hstack(blocks[:n], format="csr")


def fit_margin(x, y, penalty, weights=None):
    return Ridge(alpha=penalty, solver="lsqr", tol=1e-5).fit(x, y, sample_weight=weights)


def rmse(y, pred):
    return float(np.sqrt(np.mean((np.asarray(y) - pred) ** 2)))


def game_interval(values, games, seed=82, repetitions=500):
    """Interval for a minute-average score difference, resampling whole games."""
    _, group = np.unique(games, return_inverse=True)
    sums = np.bincount(group, weights=values)
    counts = np.bincount(group)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(sums), (repetitions, len(sums)))
    draws = sums[ix].sum(axis=1) / counts[ix].sum(axis=1)
    return np.quantile(draws, [0.025, 0.975]).tolist()
