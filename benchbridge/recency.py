"""Compare equal weighting with exponential time decay at fixed forecast horizon."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .analyze import windows
from .model import RotationDesign, fit_margin, game_interval, matrix, rmse


def weights(train, half_life):
    if not half_life:
        return None
    dates = pd.to_datetime(train.date)
    age = (dates.max() - dates).dt.days.to_numpy()
    raw = np.exp2(-age / half_life)
    return raw / raw.mean()


def run():
    states = Path("build/audited")
    for year in (2024, 2025):
        train = windows(states, range(2020, year))
        later = windows(states, [year])
        design = RotationDesign(train)
        x, v = [matrix(design.blocks(d), "lineups") for d in (train, later)]
        if year == 2024:
            trials = []
            for days in (90, 180, 365, 730):
                for alpha in (100, 500, 2000, 8000):
                    pred = fit_margin(x, train.change, alpha, weights(train, days)).predict(v)
                    trials.append((rmse(later.change, pred), days, alpha))
            _, days, alpha = min(trials)
            print("Validation-selected decay (RMSE, days, penalty):", min(trials))
        base = fit_margin(x, train.change, 2000).predict(v)
        candidate = fit_margin(x, train.change, alpha, weights(train, days)).predict(v)
        close = (later.period == 4) & later.clock.between(61, 360) & (later.margin.abs() <= 5)
        for label, mask in [("all", np.ones(len(later), dtype=bool)), ("timeout", close)]:
            y = later.change[mask].to_numpy()
            gain = (y-base[mask])**2 - (y-candidate[mask])**2
            ci = game_interval(gain, later.game[mask].to_numpy(dtype=str))
            print(year, label, len(y), "RMSE current / decay", rmse(y, base[mask]),
                  rmse(y, candidate[mask]), "MSE gain and game interval", gain.mean(), ci)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
