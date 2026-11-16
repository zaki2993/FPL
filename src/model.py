"""Train the points model and test it on the validation season.

Usage:
  .venv/bin/python src/model.py          train the model with PARAMS and show the scores
  .venv/bin/python src/model.py --tune   try the settings in GRID and show a table

The model is LightGBM. It predicts the FPL points of one player in one match.

The seasons:
  train       2020/21 to 2024/25. 2020/21 GW1-5 is not used, because the
              player history starts in 2020/21 (all players look new there).
  validation  2025/26. The model never sees it in the training.
  test        2026/27. Not used here.

The number of trees: first, the model trains on 2020/21-2023/24 and stops
when 2024/25 does not improve. Then the model trains again on all the train
seasons with that number of trees. Thus 2025/26 does not choose anything.

The 2-part model (the AIrsenal idea):
  1. the minutes part gives the chance of 0, 1-59 and 60+ minutes
     (LightGBM with 3 classes)
  2. the points part gives the points when the player plays 1-59 minutes,
     and the points when he plays 60+ minutes (2 LightGBM models, each one
     trained only on the matches of its group)
  prediction = P(1-59) x points(1-59) + P(60+) x points(60+)
  A player with 0 minutes always gets 0 points.

The injury news (after the model): FPL's "chance of playing next round" at
the deadline (news_chance in features.csv). The prediction is multiplied by
the chance: 0% gives 0 points, 50% gives half. With no news, nothing changes.
The news exists only from 2025/26 GW4, so the model cannot learn it. Thus it
is a step after the model, and its scores use only the gameweeks with news.

The baseline: the average points of the player in the last 6 matches.
The scores on 2025/26:
  1. the mean error for all rows (MAE and RMSE)
  2. the mean error for the usual starters (started 3 or more of the last 6
     matches). This uses a value from before the match, not the real minutes.
  3. the top players: in each gameweek, the 20 players with the highest
     prediction, and the mean of their real points. A double gameweek adds
     the 2 matches of a player.

The tuning (--tune) tries each setting in GRID with the same steps, and
shows the scores on 2025/26. The best setting goes into PARAMS by hand.
2025/26 is the validation season, so it chooses the settings. 2026/27 stays
untouched for the final test.

Output:
  models/lgbm.txt   the 1-part model (not written by --tune)
"""
import argparse
import itertools
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES = os.path.join(ROOT, "data", "processed", "features.csv")
MODEL = os.path.join(ROOT, "models", "lgbm.txt")

TRAIN = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
VALID = "2025-26"
SKIP_GWS = 5  # 2020/21 GW1-5 is not used
TARGET = "points"
# These columns are not inputs. "minutes" is from the same match. "news_chance" is used after the model.
IDS = ["season", "gw", "fixture", "element", "code", "name", "team", "opponent",
       "kickoff_time", "minutes", "points", "news_chance"]
TOP = 20  # the top players in each gameweek

PARAMS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 0,
    "verbose": -1,
}
# The minutes part: 3 classes (0 minutes, 1-59 minutes, 60+ minutes).
MINUTES_PARAMS = {**PARAMS, "objective": "multiclass", "num_class": 3}
BAND = "band"  # the minutes group of the match (only a target, never an input)
MAX_TREES = 5000
STOP = 100  # stop when the score does not improve for 100 trees

# The settings that --tune tries. Each one changes PARAMS. 4 x 3 x 2 x 2 = 48 settings.
GRID = {
    "num_leaves": [7, 15, 31, 63],  # the size of each tree
    "min_data_in_leaf": [50, 200, 800],  # the rows in each leaf (more = smoother)
    "feature_fraction": [0.5, 0.8],  # the share of the inputs that each tree uses
    "lambda_l2": [1.0, 50.0],  # the pull of the leaf values to 0
}


def load():
    data = pd.read_csv(FEATURES, low_memory=False)
    data["position"] = data["position"].astype("category")
    data = data[~((data["season"] == TRAIN[0]) & (data["gw"] <= SKIP_GWS))]
    return data


def fit(params, train_rows, columns, target=TARGET):
    """Choose the number of trees on 2024/25, then train on all the train seasons."""
    early = train_rows[train_rows["season"] != TRAIN[-1]]
    late = train_rows[train_rows["season"] == TRAIN[-1]]
    model = lgb.train(params, lgb.Dataset(early[columns], early[target]), num_boost_round=MAX_TREES,
                      valid_sets=[lgb.Dataset(late[columns], late[target])],
                      callbacks=[lgb.early_stopping(STOP, verbose=False)])
    trees = model.best_iteration
    return lgb.train(params, lgb.Dataset(train_rows[columns], train_rows[target]), num_boost_round=trees), trees


def two_part(train_rows, valid, columns):
    """The 2-part model: the minutes part x the points part. Returns the predictions for valid."""
    train_rows = train_rows.assign(**{BAND: np.select([train_rows["minutes"] >= 60, train_rows["minutes"] > 0],
                                                      [2, 1], 0)})
    minutes, trees = fit(MINUTES_PARAMS, train_rows, columns, BAND)
    chance = minutes.predict(valid[columns])  # columns: P(0), P(1-59), P(60+)
    print(f"Minutes part: {trees} trees")
    pred = np.zeros(len(valid))
    for band, label in ((1, "1-59 minutes"), (2, "60+ minutes")):
        points, trees = fit(PARAMS, train_rows[train_rows[BAND] == band], columns)
        pred += chance[:, band] * points.predict(valid[columns])
        print(f"Points part, {label}: {trees} trees")
    return pred


def errors(real, pred):
    return np.mean(np.abs(real - pred)), np.sqrt(np.mean((real - pred) ** 2))


def top_by_gw(rows, pred):
    """The mean real points of the TOP players with the highest prediction, for each gameweek."""
    gw = rows[["gw", "code", TARGET]].assign(pred=pred).groupby(["gw", "code"], as_index=False).sum()
    top = gw.sort_values(["pred", "code"], ascending=False, kind="stable").groupby("gw").head(TOP)
    return top.groupby("gw")[TARGET].mean()


def top_points(rows, pred):
    return top_by_gw(rows, pred).mean()


def with_news(rows, pred):
    """The prediction x the FPL chance of playing at the deadline (no change without news)."""
    chance = rows["news_chance"].to_numpy()
    return np.where(np.isnan(chance), pred, pred * chance / 100)


def report(title, rows, preds):
    """Print the scores of each prediction in preds ({name: prediction}) on rows."""
    real = rows[TARGET].to_numpy()
    starters = (rows["p_start_6"] >= 0.5).to_numpy()
    names = list(preds)
    print(f"\n{title}")
    print(f"  {'':32}" + "".join(f"{n:>14}" for n in names))
    for label, mask in (("all rows", slice(None)), ("usual starters", starters)):
        for i, kind in enumerate(("MAE", "RMSE")):
            values = [errors(real[mask], preds[n][mask])[i] for n in names]
            print(f"  {kind + ', ' + label:32}" + "".join(f"{v:14.3f}" for v in values))
    print(f"  {'top ' + str(TOP) + ' in each GW, real points':32}"
          + "".join(f"{top_points(rows, preds[n]):14.2f}" for n in names)
          + f"   (best possible: {top_points(rows, real):.2f})")


def tune(train_rows, valid, columns):
    """Try each setting in GRID. Show the scores on 2025/26.

    The table is sorted by the RMSE of the usual starters (the players that a
    team uses). "GW wins" is the number of gameweeks where the top 20 of the
    setting got more points than the top 20 of the current PARAMS. The top-20
    score has much luck, so do not choose on a small difference.
    """
    real = valid[TARGET].to_numpy()
    starters = (valid["p_start_6"] >= 0.5).to_numpy()
    names = list(GRID)
    settings = [dict(zip(names, v)) for v in itertools.product(*GRID.values())]
    current = {k: PARAMS[k] for k in names}
    results, tops = [], []
    for i, setting in enumerate(settings, 1):
        model, trees = fit({**PARAMS, **setting}, train_rows, columns)
        pred = model.predict(valid[columns])
        tops.append(top_by_gw(valid, pred))
        results.append({**setting, "trees": trees, "RMSE": errors(real, pred)[1],
                        "RMSE starters": errors(real[starters], pred[starters])[1], "top": tops[-1].mean()})
        print(f"  setting {i}/{len(settings)} done", flush=True)
    base = tops[settings.index(current)]
    for r, t in zip(results, tops):
        r["GW wins"] = int((t > base).sum())
    table = pd.DataFrame(results).sort_values("RMSE starters")
    print(f"\nScores on {VALID} (the best RMSE of the starters first). PARAMS now: {current}")
    print(table.round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Train the points model.")
    parser.add_argument("--tune", action="store_true", help="try the settings in GRID")
    args = parser.parse_args()

    data = load()
    columns = [c for c in data.columns if c not in IDS]
    train_rows = data[data["season"].isin(TRAIN)]
    valid = data[data["season"] == VALID]
    print(f"Inputs: {len(columns)}. Train rows: {len(train_rows)}. Validation rows: {len(valid)}.")
    if args.tune:
        tune(train_rows, valid, columns)
        return

    model, trees = fit(PARAMS, train_rows, columns)
    print(f"1-part model: {trees} trees (chosen on {TRAIN[-1]})")
    pred = model.predict(valid[columns])
    pred2 = two_part(train_rows, valid, columns)

    # The baseline. A new player has no average: use the mean points of the new players in training.
    new_mean = train_rows.loc[train_rows["p_pts_6"].isna(), TARGET].mean()
    base = valid["p_pts_6"].fillna(new_mean).to_numpy()

    report(f"Scores on {VALID}, all gameweeks", valid, {"1-part": pred, "2-part": pred2, "baseline": base})
    wins = int((top_by_gw(valid, pred2) > top_by_gw(valid, pred)).sum())
    print(f"  gameweeks where the 2-part top {TOP} got more points than the 1-part: {wins} of "
          f"{valid['gw'].nunique()}")

    # The injury news, on the gameweeks with news only.
    news_gws = valid.loc[valid["news_chance"].notna(), "gw"].unique()
    mask = valid["gw"].isin(news_gws).to_numpy()
    rows = valid[mask]
    if len(news_gws):
        report(f"Scores on {VALID}, the {len(news_gws)} gameweeks with injury news (GW{news_gws.min()}+)", rows,
               {"1-part": pred[mask], "1-part+news": with_news(rows, pred[mask]),
                "2-part": pred2[mask], "2-part+news": with_news(rows, pred2[mask])})

    gain = pd.Series(model.feature_importance("gain"), index=columns)
    print("\nThe 15 most important inputs (share of the gain):")
    for name, value in (gain / gain.sum()).sort_values(ascending=False).head(15).items():
        print(f"  {name:18} {value:.3f}")

    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    model.save_model(MODEL)
    print(f"\nSaved {MODEL}")


if __name__ == "__main__":
    main()
