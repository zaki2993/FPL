"""Train the points model and test it on the validation season.

Usage:
  .venv/bin/python src/model.py          train the models and show the scores
  .venv/bin/python src/model.py --tune   try the settings in GRID and show a table

The model uses LightGBM. It predicts the FPL points of one player in one match.

The seasons:
  train       2020/21 to 2024/25. 2020/21 GW1-5 is not used, because the
              player history starts in 2020/21 (all players look new there).
  validation  2025/26. The model never sees it in the training.
  test        2026/27. Not used here.

The number of trees: first, the model trains on 2020/21-2023/24 and stops
when 2024/25 does not improve. Then the model trains again on all the train
seasons with that number of trees. Thus 2025/26 does not choose anything.

The models:
  1. 1-part model: LightGBM regression on FPL points, averaged over 3 seeds.
  2. 2-part model (the AIrsenal idea): P(1-59) x points(1-59) + P(60+) x points(60+).
  3. component model: predicts minutes band (0, 1-59, 60+), clean sheets, goals,
     assists, bonus, defensive contribution, and remaining points, then sums
     them with the FPL rules for each position.
  4. blend: 0.5 x 1-part + 0.5 x component.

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

Output:
  models/ensemble/      the 3-seed 1-part and component models (not written by --tune)
"""
import argparse
import itertools
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES = os.path.join(ROOT, "data", "processed", "features.csv")
PLAYERS = os.path.join(ROOT, "data", "processed", "players.csv")
ENSEMBLE_DIR = os.path.join(ROOT, "models", "ensemble")

TRAIN = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
VALID = "2025-26"
SKIP_GWS = 5  # 2020/21 GW1-5 is not used
TARGET = "points"
# These columns are not inputs. "minutes" is from the same match. "news_chance" is used after the model.
IDS = ["season", "gw", "fixture", "element", "code", "name", "team", "opponent",
       "kickoff_time", "minutes", "points", "news_chance"]
TOP = 20  # the top players in each gameweek
SEEDS = (0, 1, 2)
BLEND_WEIGHT = 0.5  # weight of the 1-part model in the blend (1 - weight for component)

PARAMS = {
    "objective": "regression",
    "learning_rate": 0.015,
    "num_leaves": 15,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 20.0,
    "seed": 0,
    "verbose": -1,
}
# The component models use a higher learning rate to keep training fast.
COMP_PARAMS = {**PARAMS, "learning_rate": 0.03}
# The minutes part: 3 classes (0 minutes, 1-59 minutes, 60+ minutes).
MINUTES_PARAMS = {**PARAMS, "objective": "multiclass", "num_class": 3}
BAND = "band"  # the minutes group of the match (only a target, never an input)
MAX_TREES = 5000
ONE_SEASON_SPLIT = 25  # one train season only: the trees are chosen on its gameweeks after 25
STOP = 100  # stop when the score does not improve for 100 trees

GOAL_POINTS = {"GK": 10.0, "DEF": 6.0, "MID": 5.0, "FWD": 4.0}  # the FPL rules now
GK_GOAL_START, GK_GOAL_OLD = "2024-25", 6.0  # a GK goal gave 6 points before 2024/25
CS_POINTS = {"GK": 4.0, "DEF": 4.0, "MID": 1.0, "FWD": 0.0}
PLAYER_COMPONENT_COLS = [
    "season", "gw", "fixture", "element", "goals_scored", "assists", "clean_sheets", "bonus",
    "fm_tackles", "fm_clearances", "fm_blocks", "fm_interceptions", "fm_recoveries",
]

# The settings that --tune tries. Each one changes PARAMS. 4 x 3 x 2 x 2 = 48 settings.
GRID = {
    "num_leaves": [7, 15, 31, 63],  # the size of each tree
    "min_data_in_leaf": [50, 200, 800],  # the rows in each leaf (more = smoother)
    "feature_fraction": [0.5, 0.8],  # the share of the inputs that each tree uses
    "lambda_l2": [1.0, 20.0, 50.0],  # the pull of the leaf values to 0
}


def load():
    data = pd.read_csv(FEATURES, low_memory=False)
    data["position"] = data["position"].astype("category")
    data = data[~((data["season"] == TRAIN[0]) & (data["gw"] <= SKIP_GWS))]
    return data


def load_with_components():
    """Load features and join the match component targets from players.csv."""
    data = load()
    pl = pd.read_csv(PLAYERS, usecols=PLAYER_COMPONENT_COLS)
    df = data.merge(pl, on=["season", "gw", "fixture", "element"], how="left", validate="one_to_one")
    cbit = df[["fm_tackles", "fm_clearances", "fm_blocks", "fm_interceptions"]].fillna(0).sum(axis=1)
    cbirt = cbit + df["fm_recoveries"].fillna(0)
    df["dc_hit"] = np.where(df["position"] == "DEF", (cbit >= 10).astype(float),
                   np.where(df["position"].isin(["MID", "FWD"]), (cbirt >= 12).astype(float), 0.0))
    return df


def fit(params, train_rows, columns, target=TARGET):
    """Choose the number of trees on 2024/25, then train on all the train seasons.

    With one train season (the 2021/22 test of evaluate.py): the trees are chosen on its gameweeks
    after ONE_SEASON_SPLIT (2020/21 GW26-38, trained on GW6-25).
    """
    late_rows = train_rows["season"] == TRAIN[-1]
    if len(TRAIN) == 1:
        late_rows = train_rows["gw"] > ONE_SEASON_SPLIT
    early = train_rows[~late_rows]
    late = train_rows[late_rows]
    model = lgb.train(params, lgb.Dataset(early[columns], early[target]), num_boost_round=MAX_TREES,
                      valid_sets=[lgb.Dataset(late[columns], late[target])],
                      callbacks=[lgb.early_stopping(STOP, verbose=False)])
    trees = model.best_iteration
    return lgb.train(params, lgb.Dataset(train_rows[columns], train_rows[target]), num_boost_round=trees), trees


def one_part_ensemble(train_rows, columns, seeds=SEEDS):
    """Train the 1-part model for each seed. Returns [(model, trees), ...]."""
    models = []
    for s in seeds:
        m, trees = fit({**PARAMS, "seed": s}, train_rows, columns)
        models.append((m, trees))
    return models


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


def component_model(train_rows, columns, seed=0):
    """Train the component models on train_rows. Returns a dict of trained boosters."""
    params = {**COMP_PARAMS, "seed": seed}
    tr = train_rows.copy()
    g_w = tr["position"].map(GOAL_POINTS).astype(float)
    g_w = g_w.where(~((tr["position"] == "GK") & (tr["season"] < GK_GOAL_START)), GK_GOAL_OLD)
    cs_w = tr["position"].map(CS_POINTS).astype(float)
    tr["rem"] = (tr[TARGET]
                 - np.where(tr["minutes"] >= 60, 2.0, np.where(tr["minutes"] > 0, 1.0, 0.0))
                 - g_w * tr["goals_scored"]
                 - 3.0 * tr["assists"]
                 - cs_w * tr["clean_sheets"] * (tr["minutes"] >= 60)
                 - tr["bonus"]
                 - 2.0 * tr["dc_hit"])
    tr[BAND] = np.select([tr["minutes"] >= 60, tr["minutes"] > 0], [2, 1], 0)
    tr["is_60"] = (tr["minutes"] >= 60).astype(float)

    tr_played = tr[tr["minutes"] > 0]
    tr_60 = tr[tr["minutes"] >= 60]
    cols_60 = [*columns, "is_60"]

    models = {}
    models["minutes"], t_min = fit({**params, "objective": "multiclass", "num_class": 3}, tr, columns, BAND)
    models["clean_sheets"], t_cs = fit({**params, "objective": "binary"}, tr_60, columns, "clean_sheets")
    print(f"Component models: minutes={t_min}t, clean_sheets={t_cs}t", end="")
    for target, obj in (("goals_scored", "poisson"), ("assists", "poisson"),
                        ("bonus", "regression"), ("dc_hit", "binary"), ("rem", "regression")):
        models[target], t = fit({**params, "objective": obj}, tr_played, cols_60, target)
        print(f", {target}={t}t", end="")
    print()
    return models


def predict_component(models, rows, columns):
    """Predict expected FPL points from the trained component boosters."""
    pb = models["minutes"].predict(rows[columns])  # P(0), P(1-59), P(60+)
    p159, p60 = pb[:, 1], pb[:, 2]
    pred = 1.0 * p159 + 2.0 * p60

    cs_w = rows["position"].map(CS_POINTS).astype(float).to_numpy()
    goal_w = rows["position"].map(GOAL_POINTS).astype(float).to_numpy()
    pred += cs_w * models["clean_sheets"].predict(rows[columns]) * p60

    r_60 = rows[columns].assign(is_60=1.0)
    r_159 = rows[columns].assign(is_60=0.0)
    for target, weight in (("goals_scored", goal_w), ("assists", 3.0),
                           ("bonus", 1.0), ("dc_hit", 2.0), ("rem", 1.0)):
        m = models[target]
        pred += weight * (p60 * m.predict(r_60) + p159 * m.predict(r_159))
    return pred


def save_ensemble(one_part_models, comp_models, columns, directory=ENSEMBLE_DIR):
    """Save the 1-part seeds, component boosters, and column list for inference."""
    os.makedirs(directory, exist_ok=True)
    one_part_paths = []
    for i, (m, _) in enumerate(one_part_models):
        name = f"one_part_seed{i}.txt"
        m.save_model(os.path.join(directory, name))
        one_part_paths.append(name)
    comp_paths = {}
    for name, m in comp_models.items():
        fname = f"comp_{name}.txt"
        m.save_model(os.path.join(directory, fname))
        comp_paths[name] = fname
    manifest = {"columns": columns, "blend_weight": BLEND_WEIGHT,
                "one_part": one_part_paths, "components": comp_paths}
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def predict_blend(rows, directory=ENSEMBLE_DIR):
    """Load the saved ensemble and predict blended FPL points for rows.

    The injury news is not in this prediction. Use with_news(rows, prediction) after it.
    """
    with open(os.path.join(directory, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    cols = manifest["columns"]
    p1 = np.mean([lgb.Booster(model_file=os.path.join(directory, p)).predict(rows[cols])
                  for p in manifest["one_part"]], axis=0)
    comp = {name: lgb.Booster(model_file=os.path.join(directory, p))
            for name, p in manifest["components"].items()}
    p_comp = predict_component(comp, rows, cols)
    w = manifest["blend_weight"]
    return w * p1 + (1.0 - w) * p_comp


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

    if args.tune:
        data = load()
        columns = [c for c in data.columns if c not in IDS]
        train_rows = data[data["season"].isin(TRAIN)]
        valid = data[data["season"] == VALID]
        print(f"Inputs: {len(columns)}. Train rows: {len(train_rows)}. Validation rows: {len(valid)}.")
        tune(train_rows, valid, columns)
        return

    feat_cols = [c for c in load().columns if c not in IDS]
    data = load_with_components()
    train_rows = data[data["season"].isin(TRAIN)]
    valid = data[data["season"] == VALID]
    print(f"Inputs: {len(feat_cols)}. Train rows: {len(train_rows)}. Validation rows: {len(valid)}.")

    one_part_models = one_part_ensemble(train_rows, feat_cols)
    print(f"1-part ensemble ({len(one_part_models)} seeds): {[t for _, t in one_part_models]} trees (chosen on {TRAIN[-1]})")
    pred = np.mean([m.predict(valid[feat_cols]) for m, _ in one_part_models], axis=0)
    pred2 = two_part(train_rows, valid, feat_cols)
    comp_models = component_model(train_rows, feat_cols)
    pred_comp = predict_component(comp_models, valid, feat_cols)
    pred_blend = BLEND_WEIGHT * pred + (1.0 - BLEND_WEIGHT) * pred_comp

    # The baseline. A new player has no average: use the mean points of the new players in training.
    new_mean = train_rows.loc[train_rows["p_pts_6"].isna(), TARGET].mean()
    base = valid["p_pts_6"].fillna(new_mean).to_numpy()

    report(f"Scores on {VALID}, all gameweeks", valid,
           {"1-part": pred, "2-part": pred2, "component": pred_comp, "blend": pred_blend, "baseline": base})
    wins = int((top_by_gw(valid, pred_blend) > top_by_gw(valid, pred)).sum())
    print(f"  gameweeks where the blend top {TOP} got more points than 1-part: {wins} of "
          f"{valid['gw'].nunique()}")

    # The injury news, on the gameweeks with news only.
    news_gws = valid.loc[valid["news_chance"].notna(), "gw"].unique()
    mask = valid["gw"].isin(news_gws).to_numpy()
    rows = valid[mask]
    if len(news_gws):
        report(f"Scores on {VALID}, the {len(news_gws)} gameweeks with injury news (GW{news_gws.min()}+)", rows,
               {"1-part+news": with_news(rows, pred[mask]),
                "2-part+news": with_news(rows, pred2[mask]),
                "comp+news": with_news(rows, pred_comp[mask]),
                "blend+news": with_news(rows, pred_blend[mask])})

    gain = pd.Series(one_part_models[0][0].feature_importance("gain"), index=feat_cols)
    print("\nThe 15 most important inputs (share of the gain, 1-part seed 0):")
    for name, value in (gain / gain.sum()).sort_values(ascending=False).head(15).items():
        print(f"  {name:18} {value:.3f}")

    save_ensemble(one_part_models, comp_models, feat_cols)
    print(f"\nSaved {ENSEMBLE_DIR}")


if __name__ == "__main__":
    main()

