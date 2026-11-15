"""Train the points model and test it on the validation season.

Usage:
  .venv/bin/python src/model.py

The model is LightGBM. It predicts the FPL points of one player in one match.

The seasons:
  train       2020/21 to 2024/25. 2020/21 GW1-5 is not used, because the
              player history starts in 2020/21 (all players look new there).
  validation  2025/26. The model never sees it in the training.
  test        2026/27. Not used here.

The number of trees: first, the model trains on 2020/21-2023/24 and stops
when 2024/25 does not improve. Then the model trains again on all the train
seasons with that number of trees. Thus 2025/26 does not choose anything.

The baseline: the average points of the player in the last 6 matches.
The scores on 2025/26:
  1. the mean error for all rows (MAE and RMSE)
  2. the mean error for the usual starters (started 3 or more of the last 6
     matches). This uses a value from before the match, not the real minutes.
  3. the top players: in each gameweek, the 20 players with the highest
     prediction, and the mean of their real points. A double gameweek adds
     the 2 matches of a player.

Output:
  models/lgbm.txt   the model
"""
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
# These columns are not inputs. "minutes" is from the same match.
IDS = ["season", "gw", "fixture", "element", "code", "name", "team", "opponent",
       "kickoff_time", "minutes", "points"]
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
MAX_TREES = 5000
STOP = 100  # stop when the score does not improve for 100 trees


def load():
    data = pd.read_csv(FEATURES, low_memory=False)
    data["position"] = data["position"].astype("category")
    data = data[~((data["season"] == TRAIN[0]) & (data["gw"] <= SKIP_GWS))]
    return data


def train(rows, columns, trees):
    return lgb.train(PARAMS, lgb.Dataset(rows[columns], rows[TARGET]), num_boost_round=trees)


def errors(real, pred):
    return np.mean(np.abs(real - pred)), np.sqrt(np.mean((real - pred) ** 2))


def top_points(rows, pred):
    """The mean real points of the TOP players with the highest prediction, in each gameweek."""
    gw = rows[["gw", "code", TARGET]].assign(pred=pred).groupby(["gw", "code"], as_index=False).sum()
    top = gw.sort_values(["pred", "code"], ascending=False, kind="stable").groupby("gw").head(TOP)
    return top.groupby("gw")[TARGET].mean().mean()


def main():
    data = load()
    columns = [c for c in data.columns if c not in IDS]
    train_rows = data[data["season"].isin(TRAIN)]
    valid = data[data["season"] == VALID]
    print(f"Inputs: {len(columns)}. Train rows: {len(train_rows)}. Validation rows: {len(valid)}.")

    # The number of trees: train on 2020/21-2023/24, stop on 2024/25.
    early = train_rows[train_rows["season"] != TRAIN[-1]]
    late = train_rows[train_rows["season"] == TRAIN[-1]]
    model = lgb.train(PARAMS, lgb.Dataset(early[columns], early[TARGET]), num_boost_round=MAX_TREES,
                      valid_sets=[lgb.Dataset(late[columns], late[TARGET])],
                      callbacks=[lgb.early_stopping(STOP, verbose=False)])
    trees = model.best_iteration
    print(f"Trees: {trees} (chosen on {TRAIN[-1]})")

    model = train(train_rows, columns, trees)
    pred = model.predict(valid[columns])

    # The baseline. A new player has no average: use the mean points of the new players in training.
    new_mean = train_rows.loc[train_rows["p_pts_6"].isna(), TARGET].mean()
    base = valid["p_pts_6"].fillna(new_mean).to_numpy()

    real = valid[TARGET].to_numpy()
    starters = (valid["p_start_6"] >= 0.5).to_numpy()
    print(f"\nScores on {VALID}             model   baseline")
    for label, mask in (("all rows", slice(None)), ("usual starters", starters)):
        m, b = errors(real[mask], pred[mask]), errors(real[mask], base[mask])
        print(f"  MAE, {label:14}       {m[0]:6.3f}   {b[0]:6.3f}")
        print(f"  RMSE, {label:14}      {m[1]:6.3f}   {b[1]:6.3f}")
    best = top_points(valid, real)
    print(f"  top {TOP} in each GW, real points  {top_points(valid, pred):6.2f}   {top_points(valid, base):6.2f}"
          f"   (best possible: {best:.2f})")

    gain = pd.Series(model.feature_importance("gain"), index=columns)
    print("\nThe 15 most important inputs (share of the gain):")
    for name, value in (gain / gain.sum()).sort_values(ascending=False).head(15).items():
        print(f"  {name:18} {value:.3f}")

    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    model.save_model(MODEL)
    print(f"\nSaved {MODEL}")


if __name__ == "__main__":
    main()
