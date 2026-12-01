"""Prepare the static dashboard using only fitted snapshots and approved replay data."""
import json
from pathlib import Path
from shutil import copyfile

import pandas as pd


def prepare():
    results = Path("build/results")
    dest = Path("dashboard/dist/data")
    dest.mkdir(parents=True, exist_ok=True)
    cases = json.loads((results / "team_examples.json").read_text(encoding="utf-8"))
    cases["TOR"] = json.loads((results / "pressure_example.json").read_text(encoding="utf-8"))
    games = pd.read_parquet("build/audited/2025.parquet", columns=["game", "home", "away"])
    games = games.drop_duplicates("game").set_index("game")
    output = {}
    for team, case in cases.items():
        game = games.loc[case["game"]]
        output[team] = dict(request=case["request"], opponent=game.away if game.home == team else game.home)
    (dest / "cases.json").write_text(json.dumps(output, separators=(",", ":")), encoding="utf-8")
    for name in ["model_through_2025.json", "model_through_2026.json"]:
        copyfile(results / name, dest / name)
    # Pages serves this directory directly from the submission repository's main branch.
    pages = Path("docs")
    (pages / "data").mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "style.css", "app.mjs", "rotation.mjs", "data/cases.json",
                 "data/model_through_2025.json", "data/model_through_2026.json"):
        copyfile(dest.parent / name, pages / name)
    (pages / ".nojekyll").touch()


if __name__ == "__main__":
    prepare()
