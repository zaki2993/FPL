"""Diverse multi-paradigm experts for FPL expected points forecasting (v4).

Paradigms:
  1. xgb        Depthwise GBDT direct regressor (XGBoost, 2 seeds).
  2. scoring    Market-anchored structural component GBDT (LightGBM) with
                Dixon-Coles CS, dedicated GK saves Poisson expectation,
                Rao-Blackwell attack shares, DC, and conserved team goal budget.
  3. lineup     Poisson-binomial fixed-places (1 GK + 10 outfield) lineup GBDT
                with separate starter and bench models.
  4. glm_ridge  Pure tree-free 1-part parametric Ridge GLM with physics-informed
                availability x market x talent interactions (deterministic).
  5. mlp_nn     Pure tree-free 2-layer Residual Neural Network (SiLU + skip +
                AdamW + cosine LR, pure NumPy, 2 seeds).

All experts are strictly causal: every scaler, bonus rate, share scale, clean
sheet factor, and early-stopping epoch is fit strictly on train (and early
seasons only when selecting stopping iterations/hyperparameters on late).
"""
import math

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, gammaln

import model

TEAM_KEY = ["season", "fixture", "team"]
PLAYER_KEY = ["season", "fixture", "element"]

LGB_PARAMS = {
    **model.PARAMS,
    "num_threads": 4,
    "num_leaves": 21,
    "learning_rate": 0.035,
    "min_data_in_leaf": 150,
    "feature_fraction": 0.7,
    "max_bin": 127,
}

# Focused, non-bloated extra features from next_features.pkl (~175 cols):
# keeps both unshrunk star shares and exposure-shrunk rates while dropping
# noisy raw team-stat bloat that caused split dilution on 2025-26.
CURATED_EXTRA_COLS = [
    # Pre-deadline fplcache snapshot & parsed news intelligence
    "fc_chance", "fc_status", "fc_news_age_h",
    "fc_pen_order", "fc_fk_order", "fc_corner_order", "fc_ep_next",
    "fc_cost_change_start", "fc_cost_change_event", "fc_form",
    "fc_news_has_text", "fc_news_loan_out", "fc_news_suspended",
    "fc_news_illness_knock", "fc_news_muscle_joint", "fc_days_to_back",
    # Dixon-Coles + Asian Handicap opening market
    "mkt_dc_attack", "mkt_dc_against", "mkt_dc_cs", "mkt_dc_conc_pairs",
    "mkt_ah_team", "mkt_has_odds", "best_attack", "best_against",
    # Transfermarkt causal player valuations & physical profile
    "tm_log_val", "tm_val_chg_1y", "tm_age", "tm_height",
    # Coach, formation, and player tactical role
    "backline", "team_coach_n", "matches_with_backline",
    "role_depth", "role_width", "role_wide",
    # Multi-horizon playing time, workload, discipline, price/own velocity, conditional durations
    "mins2_start", "mins2_full", "mins2_minutes", "mins2_played", "mins2_cameo", "mins2_picked",
    "mins12_start", "mins12_full", "mins12_minutes", "mins12_played", "mins12_cameo", "mins12_picked",
    "days_last_team_move", "days_last_injury_exit", "days_last_play",
    "p_min_14d", "p_starts_14d", "season_played_share", "p_season_yellows", "p_one_from_ban",
    "price_change_season", "own_change_1gw",
    "start_min_ewm", "start_full_ewm", "sub_min_ewm",
    "healthy_full", "healthy_start", "healthy_minutes",
    "club_full", "club_start", "club_picked", "club_n",
    "coach_full", "coach_start", "coach_picked", "coach_n",
    # Exposure-stabilized player talent (focused short form + full 20-match baseline)
    "eff_exp20",
    "talent5_g", "talent5_a", "talent5_xg", "talent5_xa", "talent5_shots",
    "talent5_touches", "talent5_cbit", "talent5_bps", "talent5_ex_bps", "talent5_ict",
    "talent20_g", "talent20_a", "talent20_b", "talent20_bps", "talent20_ex_bps",
    "talent20_threat", "talent20_creation", "talent20_ict",
    "talent20_xg", "talent20_xa", "talent20_xgot", "talent20_shots", "talent20_sot",
    "talent20_touches", "talent20_chances", "talent20_big_created",
    "talent20_cbit", "talent20_recoveries", "talent20_goals_allowed", "talent20_yellow",
    "talent20_saves", "talent20_def_hit", "talent20_mid_hit",
    "talent20_pen_xg", "talent20_open_xg", "talent20_set_xg",
    # FotMob passes: player short (raw) and long (shrunk) windows, club and opponent opposition-half passes
    "talent5_acc_passes", "talent5_pass_pct", "talent5_pass_bps", "talent5_pass_share", "talent5_final_third",
    "talent20_acc_passes", "talent20_pass_pct", "talent20_pass_bps", "talent20_pass_share",
    "talent20_final_third", "talent20_crosses",
    "club_tm_opp_half_for", "club_tm3_opp_half_for", "club_tm_opp_half_share", "club_tm3_opp_half_share",
    "opp_tm_opp_half_for",
    # Both unshrunk shares/match products (sharp for stars) and shrunk versions (stable for low-sample)
    "share_g", "share_a", "share_xg", "share_xa", "share_open_xg", "share_set_xg",
    "shrunk_share_g", "shrunk_share_a", "shrunk_share_xg", "shrunk_share_xa",
    "shrunk_share_open_xg", "shrunk_share_set_xg",
    "shrunk_cbit", "shrunk_recoveries", "shrunk_saves", "shrunk_ex_bps",
    "shrunk_def_hit", "shrunk_mid_hit",
    "match_g", "match_a", "match_xg", "match_xa", "match_open_xg", "match_set_xg",
    "shrunk_match_g", "shrunk_match_a", "shrunk_match_xg", "shrunk_match_xa",
    "shrunk_match_open_xg", "shrunk_match_set_xg",
    # Focused team/opponent tactical style (no 50-column bloat)
    "club_cbit", "opp_cbit", "club_fm_xg", "opp_fm_xg",
    "club_tm_poss_for", "opp_tm_poss_for",
    "club_tm_xg_set_for", "opp_tm_xg_set_ag", "opp_tm_xg_open_ag",
    "opp_tm_sot_for", "opp_tm_touches_box_for",
    # Transfers, squad competition, missing teammates/opponents, ranks, matchup products
    "in_relative", "out_relative", "net_relative",
    "team_other_strong", "role_other_strong", "role_rank_strong",
    "team_other_coach_fit", "role_other_coach_fit", "role_rank_coach_fit",
    "week_rank_m_price", "role_rank_m_price",
    "week_rank_m_ownership", "role_rank_m_ownership",
    "week_rank_p_pts_6", "role_rank_p_pts_6",
    "week_rank_transfers_relative", "role_rank_transfers_relative",
    "role_rank_talent20_cbit", "role_rank_talent20_ex_bps",
    "role_rank_role_depth", "role_rank_role_wide",
    "role_rank_tm_val", "team_rank_tm_val",
    "role_missing_starts", "team_missing_xg_share", "team_missing_xa_share",
    "opp_missing_xg_share", "opp_missing_starts",
    "opp_work", "home_work", "match_set_threat", "match_save_env", "match_field_tilt_def",
]

# Inputs excluded from minutes/lineup classifiers (attacking rates add noise to lineup selection)
ATTACK_PREFIXES = (
    "share_", "shrunk_share_", "match_", "shrunk_match_",
    "opp_", "talent", "role_rank_talent", "team_rank_xg",
)

# Target-only columns that must NEVER appear in feature columns
TARGET_ONLY_COLS = {
    "fm_xg", "fm_npxg", "fm_xa", "fm_xgot", "goals_conceded",
    "penalties_missed", "fm_started", "saves", "bps",
    "starter", "band", "sixty", "keeper", "min_fraction",
    "penalty_goals", "open_goals",
    "points", "minutes", "goals_scored", "assists", "clean_sheets", "bonus", "dc_hit",
}

_SAVES_K = np.arange(45, dtype=float)
_SAVES_PTS = np.floor(_SAVES_K / 3.0)
_SAVES_LOG_FACT = gammaln(_SAVES_K + 1.0)


def select_columns(base_columns, extra_columns):
    """Build curated feature list preserving base_columns + vetted extra features."""
    avail = set(extra_columns)
    picked = [c for c in CURATED_EXTRA_COLS if c in avail]
    cols = [*base_columns, *picked]
    _assert_no_target_leak(cols)
    return cols


def _assert_no_target_leak(columns):
    bad = set(columns) & TARGET_ONLY_COLS
    if bad:
        raise ValueError(f"Target columns leaked into feature list: {sorted(bad)}")


def goal_rates(rows):
    """Ensure attack/against rates are always present and positive."""
    att = rows["best_attack"] if "best_attack" in rows.columns else rows["t_mkt_goals"].combine_first(rows["t_ts_goals"])
    ag = rows["best_against"] if "best_against" in rows.columns else rows["o_mkt_goals"].combine_first(rows["o_ts_goals"])
    return rows.assign(
        attack=att.fillna(1.45).clip(lower=0.25),
        against=ag.fillna(1.45).clip(lower=0.25),
    )


def targets(rows):
    """Attach match outcome target columns from players.csv for training ONLY."""
    extra = [
        "fm_xg", "fm_npxg", "fm_xa", "goals_conceded",
        "penalties_missed", "fm_started", "saves",
    ]
    stats = pd.read_csv(model.PLAYERS, usecols=[*PLAYER_KEY, *extra])
    rows = rows.merge(stats, on=PLAYER_KEY, how="left", validate="one_to_one").copy()
    rows = goal_rates(rows)
    rows["starter"] = rows["fm_started"].eq(True).astype(int)
    rows["band"] = np.select([rows["minutes"].ge(60), rows["minutes"].gt(0)], [2, 1], 0)
    rows["sixty"] = rows["band"].eq(2).astype(float)
    rows["keeper"] = rows["position"].eq("GK")
    rows["min_fraction"] = rows["minutes"].clip(upper=90) / 90.0
    penalty_xg = (rows["fm_xg"] - rows["fm_npxg"]).clip(lower=0.0)
    scored = (penalty_xg.div(0.79).round() - rows["penalties_missed"]).clip(lower=0.0).fillna(0.0)
    rows["penalty_goals"] = np.minimum(scored, rows["goals_scored"])
    rows["open_goals"] = rows["goals_scored"] - rows["penalty_goals"]
    return rows


def absence(rows):
    """True when pre-deadline news guarantees 0 minutes for this fixture."""
    return rows["fc_chance"].eq(0) & rows["m_dgw"].le(1)


def _in_deadline_pool(rows):
    """True for players eligible for pre-deadline team normalization.

    Prefer explicit `fc_in_pool` mask when present; otherwise, when a gameweek
    has a pre-deadline fplcache snapshot (any player in that (season, gw) has
    non-null fc_news_has_text), players absent from that snapshot were added
    post-deadline and must not alter teammates' team sums or lineup normalization.
    """
    if "fc_in_pool" in rows.columns:
        return rows["fc_in_pool"].astype("float64").fillna(1.0).gt(0.5).to_numpy(dtype=bool)
    if "fc_news_has_text" not in rows.columns:
        return np.ones(len(rows), dtype=bool)
    in_snap = rows["fc_news_has_text"].notna()
    gw_has_snap = in_snap.groupby([rows["season"], rows["gw"]]).transform("any")
    return (~gw_has_snap | in_snap).to_numpy(dtype=bool)


def late_rows(frame):
    """The rows that choose the number of trees: the last train season, as model.fit.

    With one train season (the 2021/22 test): its gameweeks after model.ONE_SEASON_SPLIT.
    """
    if len(model.TRAIN) == 1:
        return frame["gw"].gt(model.ONE_SEASON_SPLIT)
    return frame["season"].eq(model.TRAIN[-1])


def _fit_lgb_seeds(params, train_rows, columns, target, seeds):
    models = []
    for s in seeds:
        m, _ = model.fit({**params, "seed": int(s)}, train_rows, columns, target)
        models.append(m)
    return models


def _fit_lgb_two_stage(params, early_df, late_df, full_df, columns, y_early, y_late, y_full, seeds):
    """Choose best_iteration strictly using early-derived labels, then refit on all train."""
    models = []
    for s in seeds:
        p = {**params, "seed": int(s)}
        m0 = lgb.train(
            p,
            lgb.Dataset(early_df[columns], y_early),
            num_boost_round=model.MAX_TREES,
            valid_sets=[lgb.Dataset(late_df[columns], y_late)],
            callbacks=[lgb.early_stopping(model.STOP, verbose=False)],
        )
        trees = max(int(m0.best_iteration), 1)
        m = lgb.train(p, lgb.Dataset(full_df[columns], y_full), num_boost_round=trees)
        models.append(m)
    return models


def _pred_lgb_seeds(models, rows, columns):
    return np.mean([m.predict(rows[columns]) for m in models], axis=0)


# ---------------------------------------------------------------------------
# Expert 1: Multi-seed XGBoost (depthwise trees on curated features)
# ---------------------------------------------------------------------------

def fit_xgb(train, columns, seeds=(0, 1, 2)):
    import xgboost as xgb
    _assert_no_target_leak(columns)
    x = pd.get_dummies(train[columns], columns=["position", "fc_status"], dtype=float)
    late = late_rows(train).to_numpy()
    y = train[model.TARGET].to_numpy(dtype=float)

    d_early = xgb.DMatrix(x.loc[~late], label=y[~late], nthread=4)
    d_late = xgb.DMatrix(x.loc[late], label=y[late], nthread=4)
    d_all = xgb.DMatrix(x, label=y, nthread=4)

    boosters = []
    for s in tuple(seeds[:2]):
        params = {
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "max_depth": 5,
            "min_child_weight": 120,
            "learning_rate": 0.035,
            "reg_lambda": 23.0,
            "subsample": 0.8,
            "colsample_bytree": 0.72,
            "nthread": 4,
            "seed": int(s),
            "max_bin": 128,
        }
        first = xgb.train(
            params, d_early, num_boost_round=1500,
            evals=[(d_late, "late")], early_stopping_rounds=100, verbose_eval=False,
        )
        b = xgb.train(params, d_all, num_boost_round=first.best_iteration + 1)
        boosters.append(b)
    return boosters


def predict_xgb(boosters, rows, columns):
    import xgboost as xgb
    x = pd.get_dummies(rows[columns], columns=["position", "fc_status"], dtype=float)
    x = x.reindex(columns=boosters[0].feature_names, fill_value=0.0)
    dmat = xgb.DMatrix(x, nthread=4)
    pred = np.mean([b.predict(dmat) for b in boosters], axis=0)
    pred[absence(rows).to_numpy()] = 0.0
    return pred


# ---------------------------------------------------------------------------
# Expert 2: Constrained Lineup-Conditional 2-Part Model (clean starter + bench)
# ---------------------------------------------------------------------------

def fixed_places(prob, count):
    """Exact Poisson-binomial conditional start probabilities given exactly `count` starters."""
    pos_mask = prob > 0
    pos_count = int(pos_mask.sum())
    if pos_count == 0 or pos_count < count:
        return prob
    if pos_count == count:
        out = np.zeros_like(prob)
        out[pos_mask] = 1.0
        return out
    p = np.clip(prob, 0.0, 0.99999)
    odds = p / (1.0 - p)
    n = len(p)
    before = np.zeros((n + 1, count + 1))
    after = before.copy()
    before[0, 0] = after[n, 0] = 1.0
    for i in range(n):
        before[i + 1] = before[i]
        before[i + 1, 1:] += odds[i] * before[i, :-1]
        j = n - 1 - i
        after[j] = after[j + 1]
        after[j, 1:] += odds[j] * after[j + 1, :-1]
    denom = before[-1, count]
    if denom <= 0.0:
        return prob
    terms = before[:-1, :count] * after[1:, :count][:, ::-1]
    return np.clip(odds * terms.sum(axis=1) / denom, 0.0, 1.0)


def fit_lineup(train, columns, seeds=(0, 1, 2)):
    _assert_no_target_leak(columns)
    min_inputs = [c for c in columns if not c.startswith(ATTACK_PREFIXES)]
    s1 = (seeds[0],)
    s2 = tuple(seeds[:2])
    start_models = _fit_lgb_seeds({**LGB_PARAMS, "objective": "binary", "learning_rate": 0.04}, train, min_inputs, "starter", s1)
    starters_df = train.loc[train["starter"].eq(1)]
    bench_df = train.loc[train["starter"].eq(0)]

    start_pts = _fit_lgb_seeds(LGB_PARAMS, starters_df, columns, model.TARGET, s2)
    bench_pts = _fit_lgb_seeds(LGB_PARAMS, bench_df, columns, model.TARGET, s1)
    return {
        "start": start_models,
        "start_pts": start_pts,
        "bench_pts": bench_pts,
        "min_inputs": min_inputs,
    }


def predict_lineup(fit_obj, rows, columns):
    min_inputs = fit_obj["min_inputs"]
    p_start = _pred_lgb_seeds(fit_obj["start"], rows, min_inputs)
    absent = absence(rows).to_numpy()
    p_start[absent] = 0.0
    in_pool = _in_deadline_pool(rows)
    teams = rows.assign(keeper=rows["position"].eq("GK")).groupby([*TEAM_KEY, "keeper"], observed=True)
    for key, indices in teams.indices.items():
        pool_idx = indices[in_pool[indices]]
        if len(pool_idx):
            p_start[pool_idx] = fixed_places(p_start[pool_idx], 1 if key[-1] else 10)
    pts_start = _pred_lgb_seeds(fit_obj["start_pts"], rows, columns)
    pts_bench = _pred_lgb_seeds(fit_obj["bench_pts"], rows, columns)
    pred = p_start * pts_start + (1.0 - p_start) * pts_bench
    pred[absent] = 0.0
    return pred


# ---------------------------------------------------------------------------
# Expert 3: Structural Component Model (scoring_v3 — clean sixty conditioning)
# ---------------------------------------------------------------------------

def _bonus_rates(played):
    rates = {}
    for pos, tr in played.groupby("position", observed=True):
        x = np.column_stack([
            tr["goals_scored"], tr["assists"], tr["clean_sheets"] * tr["sixty"],
            tr["sixty"], tr["p_rating_10"].fillna(6.5), tr["m_price"],
        ])
        x -= x.mean(axis=0)
        y = tr["bonus"].to_numpy(dtype=float)
        beta = np.linalg.solve(x.T @ x + 25.0 * np.eye(x.shape[1]), x.T @ (y - y.mean()))
        rates[pos] = np.maximum(0.0, beta[:3]).tolist()
    return {
        name: {p: values[i] for p, values in rates.items()}
        for i, name in enumerate(("goal", "assist", "clean"))
    }


def _compute_remaining(df, bonus):
    goal = df["position"].map(model.GOAL_POINTS).astype(float)
    goal = goal.where(~(df["keeper"] & df["season"].lt(model.GK_GOAL_START)), model.GK_GOAL_OLD)
    goal = goal + df["position"].map(bonus["goal"]).astype(float)
    assist = 3.0 + df["position"].map(bonus["assist"]).astype(float)
    clean = df["position"].map(model.CS_POINTS).astype(float) + df["position"].map(bonus["clean"]).astype(float)
    return (
        df["points"]
        - (1.0 + df["sixty"])
        - goal * df["goals_scored"]
        - assist * df["assists"]
        - clean * df["clean_sheets"] * df["sixty"]
        + df["position"].isin(["GK", "DEF"]).astype(float) * np.floor(df["goals_conceded"] / 2.0)
        - 2.0 * df["dc_hit"]
        - df["keeper"].astype(float) * np.floor(df["saves"].fillna(0.0) / 3.0)
    )


def _compute_share_target(df, ref_df, target_col, proxy_col, realized_w):
    """Rao-Blackwell variance-reduced share target, scaled strictly from ref_df."""
    known = ref_df[proxy_col].notna()
    proxy_sum = float(ref_df.loc[known, proxy_col].sum())
    real_sum = float(ref_df.loc[known, target_col].sum())
    scale = real_sum / proxy_sum if proxy_sum > 1e-6 and real_sum > 1e-6 else 1.0
    expected = df[proxy_col].fillna(df[target_col] / scale) * scale
    return (realized_w * df[target_col] + (1.0 - realized_w) * expected) / df["attack"]


def _expected_save_pts(lam):
    """Exact Poisson E[floor(S / 3)] for expected saves lambda."""
    lam = np.clip(np.asarray(lam, dtype=float), 0.0, 15.0)
    out = np.zeros_like(lam)
    pos = lam > 0.0
    if pos.any():
        lp = lam[pos, None]
        log_p = _SAVES_K[None, :] * np.log(lp) - lp - _SAVES_LOG_FACT[None, :]
        out[pos] = (np.exp(log_p) * _SAVES_PTS[None, :]).sum(axis=1)
    return out


def _conceded_pairs(rate):
    """Exact Poisson E[floor(G / 2)] = 0.5*lam - 0.25*(1 - exp(-2*lam))."""
    rate = np.maximum(rate, 0.0)
    return 0.5 * rate - 0.25 * (1.0 - np.exp(-2.0 * rate))


def _adjust_minutes(rows, probability, settings, in_pool=None):
    """Exponential tilting so expected team minutes match historical team total (1 GK, 10 outfield)."""
    if in_pool is None:
        in_pool = np.ones(len(rows), dtype=bool)
    out = probability.copy()
    if not in_pool.any():
        return out
    sub = rows.loc[in_pool]
    prob = probability[in_pool]
    keeper = sub["position"].eq("GK")
    minutes = np.asarray(settings["band"])[keeper.to_numpy().astype(int)]
    groups = sub.assign(keeper=keeper).groupby([*TEAM_KEY, "keeper"], sort=False, observed=True)
    ids = groups.ngroup().to_numpy()
    targets_arr = np.asarray(settings["team"])[groups["keeper"].first().to_numpy().astype(int)]
    low, high = np.full(len(targets_arr), -4.0), np.full(len(targets_arr), 4.0)
    for _ in range(24):
        mid = (low + high) / 2.0
        rescaled = prob * np.exp(mid[ids, None] * minutes)
        rescaled /= np.maximum(rescaled.sum(axis=1, keepdims=True), 1e-12)
        total = np.bincount(ids, (rescaled * minutes).sum(axis=1), minlength=len(targets_arr))
        low = np.where(total < targets_arr, mid, low)
        high = np.where(total < targets_arr, high, mid)
    out[in_pool] = rescaled
    return out


def fit_scoring(train, columns, seeds=(0, 1, 2)):
    _assert_no_target_leak(columns)
    min_inputs = [c for c in columns if not c.startswith(ATTACK_PREFIXES)]
    s1 = (seeds[0],)
    s2 = tuple(seeds[:2])
    min_params = {**LGB_PARAMS, "learning_rate": 0.045, "objective": "multiclass", "num_class": 3}
    minutes_models = _fit_lgb_seeds(min_params, train, min_inputs, "band", s1)

    played = train.loc[train["band"].gt(0)].copy()
    full = played.loc[played["band"].eq(2)]
    # Condition cleanly on binary `sixty` (no predicted min_fraction train/test shift!)
    fields = [*columns, "sixty"]

    full_ag = full["against"].to_numpy(dtype=float)
    full_cs_y = full["clean_sheets"].to_numpy(dtype=float)

    def clean_loss(scale):
        p = np.clip(np.exp(-full_ag * scale), 1e-6, 1.0 - 1e-6)
        return -float(np.mean(full_cs_y * np.log(p) + (1.0 - full_cs_y) * np.log(1.0 - p)))

    clean_scale = float(minimize_scalar(clean_loss, method="bounded", bounds=(0.5, 1.6)).x)

    # Dedicated GK saves model conditioned on sixty
    gk_played = played.loc[played["keeper"]]
    gk_params = {**LGB_PARAMS, "objective": "poisson", "num_leaves": 7, "min_data_in_leaf": 50, "learning_rate": 0.035}
    saves_models = _fit_lgb_seeds(gk_params, gk_played, fields, "saves", s1)

    # Strictly separate early vs late season when constructing derived labels for early stopping
    early_mask = ~late_rows(played)
    early_pl = played.loc[early_mask]
    late_pl = played.loc[~early_mask]

    bonus_early = _bonus_rates(early_pl)
    bonus_all = _bonus_rates(played)

    rem_early = _compute_remaining(early_pl, bonus_early)
    rem_late = _compute_remaining(late_pl, bonus_early)
    rem_all = _compute_remaining(played, bonus_all)
    rem_models = _fit_lgb_two_stage(LGB_PARAMS, early_pl, late_pl, played, fields, rem_early, rem_late, rem_all, s1)

    def_models = _fit_lgb_seeds({**LGB_PARAMS, "objective": "binary"}, played, fields, "dc_hit", s1)

    # Rao-Blackwell variance-reduced attacking share targets (strictly fm_npxg for open_goals!)
    og_early = _compute_share_target(early_pl, early_pl, "open_goals", "fm_npxg", 0.80)
    og_late = _compute_share_target(late_pl, early_pl, "open_goals", "fm_npxg", 0.80)
    og_all = _compute_share_target(played, played, "open_goals", "fm_npxg", 0.80)
    og_models = _fit_lgb_two_stage(
        {**LGB_PARAMS, "objective": "poisson"}, early_pl, late_pl, played, fields, og_early, og_late, og_all, s2
    )

    ast_early = _compute_share_target(early_pl, early_pl, "assists", "fm_xa", 0.80)
    ast_late = _compute_share_target(late_pl, early_pl, "assists", "fm_xa", 0.80)
    ast_all = _compute_share_target(played, played, "assists", "fm_xa", 0.80)
    ast_models = _fit_lgb_two_stage(
        {**LGB_PARAMS, "objective": "poisson"}, early_pl, late_pl, played, fields, ast_early, ast_late, ast_all, s2
    )

    band_tbl = train.groupby(["keeper", "band"])["minutes"].mean().unstack(fill_value=0.0) / 90.0
    team_tot = train.groupby([*TEAM_KEY, "keeper"])["minutes"].sum().groupby("keeper").mean() / 90.0
    short_frac = float(played.loc[played["band"].eq(1), "min_fraction"].mean())
    settings = {
        "bonus": bonus_all,
        "band": band_tbl.to_numpy().tolist(),
        "team": team_tot.tolist(),
        "clean": clean_scale,
        "short": short_frac,
        "penalties": float(played["penalty_goals"].sum() / len(train[TEAM_KEY].drop_duplicates())),
        "assist_share": float(played["assists"].sum() / max(played["goals_scored"].sum(), 1.0)),
    }
    boosters = {
        "minutes": minutes_models,
        "saves": saves_models,
        "remaining": rem_models,
        "defence": def_models,
        "open_goals": og_models,
        "assists": ast_models,
        "min_inputs": min_inputs,
    }
    return boosters, settings


def predict_scoring(boosters, settings, rows, columns):
    min_inputs = boosters["min_inputs"]
    probability = _pred_lgb_seeds(boosters["minutes"], rows, min_inputs)
    probability[absence(rows).to_numpy()] = [1.0, 0.0, 0.0]
    in_pool = _in_deadline_pool(rows)
    _, short, full = _adjust_minutes(rows, probability, settings, in_pool=in_pool).T

    fields = [*columns, "sixty"]
    short_rows = rows[columns].assign(sixty=0.0)[fields]
    full_rows = rows[columns].assign(sixty=1.0)[fields]

    def expected(name):
        ms = boosters[name]
        return short * _pred_lgb_seeds(ms, short_rows, fields) + full * _pred_lgb_seeds(ms, full_rows, fields)

    bonus = settings["bonus"]
    pos = rows["position"]
    goal = pos.map(model.GOAL_POINTS).astype(float).to_numpy() + pos.map(bonus["goal"]).astype(float).to_numpy()
    assist = 3.0 + pos.map(bonus["assist"]).astype(float).to_numpy()
    clean = pos.map(model.CS_POINTS).astype(float).to_numpy() + pos.map(bonus["clean"]).astype(float).to_numpy()

    attack = rows["attack"].to_numpy(dtype=float)
    against = rows["against"].to_numpy(dtype=float)
    allowed = against * settings["clean"]
    p_cs = np.exp(-allowed)
    if "mkt_dc_cs" in rows.columns:
        dc_cs = rows["mkt_dc_cs"].to_numpy(dtype=float)
        has_dc = np.isfinite(dc_cs)
        p_cs = np.where(has_dc, 0.55 * p_cs + 0.45 * np.clip(dc_cs, 1e-6, 1.0), p_cs)

    predicted = short + 2.0 * full + clean * full * p_cs

    loss = full * _conceded_pairs(allowed) + short * _conceded_pairs(against * settings["short"])
    predicted -= pos.isin(["GK", "DEF"]).to_numpy(dtype=float) * loss

    is_gk = pos.eq("GK").to_numpy()
    if is_gk.any():
        lam_full = _pred_lgb_seeds(boosters["saves"], full_rows.loc[is_gk], fields)
        lam_short = _pred_lgb_seeds(boosters["saves"], short_rows.loc[is_gk], fields)
        predicted[is_gk] += full[is_gk] * _expected_save_pts(lam_full) + short[is_gk] * _expected_save_pts(lam_short)

    predicted += expected("remaining")
    predicted += 2.0 * expected("defence")

    ids = rows.groupby(TEAM_KEY, sort=False).ngroup().to_numpy()
    pool_w = in_pool.astype(float)
    penalties = settings["penalties"]
    # Consistent team penalty budget used in BOTH open_goals and penalty goals so open + pen = attack.
    team_pen = np.minimum(
        penalties * np.clip(0.80 + 0.20 * (attack / 1.45), 0.75, 1.25),
        np.maximum(attack - 0.1, 0.0),
    )
    for name, weight, rate, total in (
        ("open_goals", goal, attack - team_pen, 1.0),
        ("assists", assist, attack, settings["assist_share"]),
    ):
        share = expected(name)
        team_sum = np.bincount(ids, share * pool_w)[ids]
        scale = np.clip(total / np.maximum(team_sum, 0.05), 0.65, 1.55)
        predicted += weight * rate * share * (0.40 + 0.60 * scale)

    order = rows["fc_pen_order"].fillna(0).to_numpy(dtype=float)
    prior = rows["talent20_pen_xg"].fillna(0).to_numpy(dtype=float)
    priority = np.select([order == 1, order == 2, order == 3], [1.5, 0.3, 0.10], 0.0)
    responsibility = (0.025 + prior + priority) * (short * 0.3 + full)
    team_resp = np.bincount(ids, responsibility * pool_w)[ids]
    chance = team_pen * responsibility / np.maximum(team_resp, 0.05)
    pred = predicted + goal * chance
    pred[absence(rows).to_numpy()] = 0.0
    return pred


# ---------------------------------------------------------------------------
# Shared Physics-Informed Feature Matrix for Non-Tree Experts (GLM + MLP)
# ---------------------------------------------------------------------------

PARAMETRIC_COLS = [
    # Core minutes / availability
    "p_min_shape", "p_start_shape", "p_60_shape", "p_min_last", "p_since_played",
    "mins2_start", "mins12_start", "healthy_start", "coach_start",
    "start_min_ewm", "sub_min_ewm", "p_min_14d", "p_starts_14d",
    "m_rest_days", "m_games_14d", "m_dgw", "m_home",
    "fc_chance", "fc_ep_next", "fc_form", "fc_cost_change_start",
    "fc_news_suspended", "fc_days_to_back",
    # Core market / quality
    "m_price", "m_ownership", "price_change_season", "tm_log_val", "role_rank_tm_val",
    "best_attack", "best_against", "mkt_dc_cs", "mkt_ah_team",
    # Core talent & matchup
    "p_pts_6", "p_rating_10", "shrunk_match_xg", "shrunk_match_xa",
    "shrunk_ex_bps", "shrunk_cbit", "shrunk_saves",
    "opp_work", "match_set_threat", "match_save_env",
    # Squad / opponent context
    "role_other_strong", "role_rank_strong", "role_missing_starts",
    "team_missing_xg_share", "opp_missing_xg_share", "in_relative", "out_relative",
]


def _col_arr(rows, name, fill=0.0):
    if name not in rows.columns:
        return np.full(len(rows), fill, dtype=float)
    return rows[name].astype("float64").fillna(fill).to_numpy(dtype=float)


def _build_parametric_features(rows, stats=None):
    """Standardized, imputed feature matrix with FPL physics interaction terms (col 0 = intercept)."""
    avail = _col_arr(rows, "fc_chance", fill=100.0) / 100.0
    p60 = _col_arr(rows, "p_60_shape") * avail
    pstart_raw = _col_arr(rows, "p_start_shape")
    pstart = pstart_raw * avail
    h_raw = _col_arr(rows, "healthy_start", fill=np.nan)
    h_start_arr = np.where(np.isfinite(h_raw), h_raw, pstart_raw)
    h_start = h_start_arr * avail
    c_raw = _col_arr(rows, "coach_start", fill=np.nan)
    c_start = np.where(np.isfinite(c_raw), c_raw, h_start_arr) * avail
    m2_start = _col_arr(rows, "mins2_start") * avail
    pm = (_col_arr(rows, "p_min_shape") / 90.0) * avail

    att = _col_arr(rows, "attack", fill=1.45)
    ag = _col_arr(rows, "against", fill=1.45)
    dc_cs = _col_arr(rows, "mkt_dc_cs", fill=np.nan)
    p_cs = np.where(np.isfinite(dc_cs), np.clip(dc_cs, 1e-6, 1.0), np.exp(-ag))
    conc = _conceded_pairs(ag)

    is_gk = rows["position"].eq("GK").to_numpy(dtype=float)
    is_def = rows["position"].eq("DEF").to_numpy(dtype=float)
    is_mid = rows["position"].eq("MID").to_numpy(dtype=float)
    is_fwd = rows["position"].eq("FWD").to_numpy(dtype=float)
    pen1 = (_col_arr(rows, "fc_pen_order") == 1.0).astype(float)
    opp_miss_xg = _col_arr(rows, "opp_missing_xg_share")

    g_w = 10.0 * is_gk + 6.0 * is_def + 5.0 * is_mid + 4.0 * is_fwd
    cs_w = 4.0 * (is_gk + is_def) + 1.0 * is_mid

    feats = [
        is_gk, is_def, is_mid, is_fwd,
        avail, p60, pstart, h_start, c_start, m2_start, pm,
        # Exact FPL scoring rule physics terms
        p60 * cs_w * p_cs,
        p60 * (is_gk + is_def) * conc,
        pm * g_w * _col_arr(rows, "shrunk_match_xg"),
        pm * g_w * _col_arr(rows, "shrunk_match_g"),
        pm * g_w * _col_arr(rows, "shrunk_match_open_xg"),
        pm * 3.0 * _col_arr(rows, "shrunk_match_xa"),
        pm * 3.0 * _col_arr(rows, "shrunk_match_a"),
        pm * g_w * _col_arr(rows, "match_set_threat"),
        pm * g_w * pen1 * att,
        pm * g_w * _col_arr(rows, "p_pen_xg_38"),
        pm * is_gk * _col_arr(rows, "match_save_env"),
        pm * is_def * _col_arr(rows, "shrunk_def_hit"),
        pm * is_def * opp_miss_xg,
        pm * (is_mid + is_fwd) * _col_arr(rows, "shrunk_mid_hit"),
        pm * _col_arr(rows, "shrunk_ex_bps"),
        pm * _col_arr(rows, "p_pts_played_6"),
        pstart * _col_arr(rows, "fc_ep_next"),
        pstart * att,
        pstart * ag,
    ]
    for c in PARAMETRIC_COLS:
        if c in rows.columns:
            feats.append(rows[c].to_numpy(dtype=float, na_value=np.nan))
        else:
            feats.append(np.full(len(rows), np.nan, dtype=float))

    x = np.column_stack(feats)
    if stats is None:
        med = np.nanmedian(x, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        x_imp = np.where(np.isfinite(x), x, med[None, :])
        mu = x_imp.mean(axis=0)
        sd = x_imp.std(axis=0)
        sd = np.where(sd > 1e-6, sd, 1.0)
        x_std = np.clip((x_imp - mu) / sd, -6.0, 6.0)
        return np.column_stack([np.ones(len(x_std), dtype=float), x_std]), (med, mu, sd)
    med, mu, sd = stats
    x_imp = np.where(np.isfinite(x), x, med[None, :])
    x_std = np.clip((x_imp - mu) / sd, -6.0, 6.0)
    return np.column_stack([np.ones(len(x_std), dtype=float), x_std]), stats


# ---------------------------------------------------------------------------
# Expert 4: Pure Tree-Free 1-Part Ridge GLM (deterministic, unpenalized intercept)
# ---------------------------------------------------------------------------

def fit_glm_ridge(train):
    """Fit 1-part L2-regularized Ridge GLM with causal alpha CV on late season."""
    late = late_rows(train).to_numpy()
    alphas = (100.0, 300.0, 1000.0, 3000.0, 10000.0)
    best_a = 1000.0
    if (~late).any() and late.any():
        x_tr, st_tr = _build_parametric_features(train.loc[~late])
        x_va, _ = _build_parametric_features(train.loc[late], st_tr)
        y_tr = train.loc[~late, model.TARGET].to_numpy(dtype=float)
        y_va = train.loc[late, model.TARGET].to_numpy(dtype=float)
        reg = np.eye(x_tr.shape[1])
        reg[0, 0] = 0.0
        xtx, xty = x_tr.T @ x_tr, x_tr.T @ y_tr
        best_mse = float("inf")
        for a in alphas:
            b = np.linalg.solve(xtx + a * reg, xty)
            mse = float(np.mean((y_va - x_va @ b) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_a = a
    x_all, st_all = _build_parametric_features(train)
    y_all = train[model.TARGET].to_numpy(dtype=float)
    reg_all = np.eye(x_all.shape[1])
    reg_all[0, 0] = 0.0
    beta = np.linalg.solve(x_all.T @ x_all + best_a * reg_all, x_all.T @ y_all)
    return {"beta": beta, "stats": st_all, "alpha": best_a}


def predict_glm_ridge(fit_obj, rows):
    x, _ = _build_parametric_features(rows, fit_obj["stats"])
    pred = np.clip(x @ fit_obj["beta"], -1.0, 25.0)
    pred[absence(rows).to_numpy()] = 0.0
    return pred


# ---------------------------------------------------------------------------
# Expert 5: Pure Tree-Free Residual Neural Network (2-Layer SiLU MLP, pure NumPy)
# ---------------------------------------------------------------------------

def _silu(z):
    sig = expit(z).astype(np.float32)
    return z * sig, sig


def _mlp_init(d_in, h1, h2, y_mean, rng):
    return {
        "W1": rng.normal(0.0, math.sqrt(2.0 / d_in), size=(d_in, h1)).astype(np.float32),
        "b1": np.zeros(h1, dtype=np.float32),
        "W2": rng.normal(0.0, math.sqrt(2.0 / h1), size=(h1, h2)).astype(np.float32),
        "b2": np.zeros(h2, dtype=np.float32),
        "W3": rng.normal(0.0, math.sqrt(1.0 / h2), size=(h2, 1)).astype(np.float32),
        "b3": np.array([y_mean], dtype=np.float32),
        "Ws": np.zeros((d_in, 1), dtype=np.float32),
    }


def _mlp_forward(params, x):
    z1 = x @ params["W1"] + params["b1"]
    a1, s1 = _silu(z1)
    z2 = a1 @ params["W2"] + params["b2"]
    a2, s2 = _silu(z2)
    pred = (a2 @ params["W3"] + params["b3"] + x @ params["Ws"]).ravel()
    return pred, (z1, a1, s1, z2, a2, s2)


def _train_mlp_one(x_tr, y_tr, w_tr, x_va, y_va, seed, max_epochs=24, batch_size=512,
                   lr_init=2.5e-3, wd=4e-3, h1=64, h2=32, fixed_epochs=None):
    rng = np.random.default_rng(int(seed))
    n, d_in = x_tr.shape
    y_mean = float(np.average(y_tr, weights=w_tr))
    params = _mlp_init(d_in, h1, h2, y_mean, rng)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    decay_keys = {"W1", "W2", "W3", "Ws"}
    step = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n_epochs = int(fixed_epochs) if fixed_epochs is not None else max_epochs
    best_val = float("inf")
    best_epoch = 1
    no_imp = 0

    for ep in range(1, n_epochs + 1):
        # Always follow the same max_epochs cosine schedule so refit matches validation exactly
        lr = lr_init * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(max_epochs, 1)))
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = x_tr[idx]
            yb = y_tr[idx]
            wb = w_tr[idx]
            w_sum = float(wb.sum())
            if w_sum <= 0.0:
                continue

            pred, (z1, a1, s1, z2, a2, s2) = _mlp_forward(params, xb)
            # Weighted MSE derivative dL/dpred
            dpred = ((2.0 / w_sum) * wb * (pred - yb))[:, None]

            gWs = xb.T @ dpred
            gW3 = a2.T @ dpred
            gb3 = dpred.sum(axis=0)

            da2 = dpred @ params["W3"].T
            dz2 = da2 * (s2 * (1.0 + z2 * (1.0 - s2)))
            gW2 = a1.T @ dz2
            gb2 = dz2.sum(axis=0)

            da1 = dz2 @ params["W2"].T
            dz1 = da1 * (s1 * (1.0 + z1 * (1.0 - s1)))
            gW1 = xb.T @ dz1
            gb1 = dz1.sum(axis=0)

            grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3, "Ws": gWs}
            step += 1
            b1_corr = 1.0 - beta1 ** step
            b2_corr = 1.0 - beta2 ** step
            for k, g in grads.items():
                np.clip(g, -5.0, 5.0, out=g)
                m[k] = beta1 * m[k] + (1.0 - beta1) * g
                v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                m_hat = m[k] / b1_corr
                v_hat = v[k] / b2_corr
                if k in decay_keys:
                    params[k] -= lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * params[k])
                else:
                    params[k] -= lr * (m_hat / (np.sqrt(v_hat) + eps))

        if fixed_epochs is None and x_va is not None:
            vp, _ = _mlp_forward(params, x_va)
            val_mse = float(np.mean((y_va - vp) ** 2))
            if val_mse < best_val - 1e-5:
                best_val = val_mse
                best_epoch = ep
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= 5:
                    break

    return params, best_epoch


def fit_mlp_nn(train, seeds=(0, 1, 2)):
    """Fit 2-seed Residual MLP with strictly causal validation-season early stopping."""
    late = late_rows(train).to_numpy()
    # Drop intercept column (MLP has explicit bias b1/b2/b3)
    x_all_full, st_all = _build_parametric_features(train)
    x_all = x_all_full[:, 1:].astype(np.float32)
    y_all = train[model.TARGET].to_numpy(dtype=np.float32)
    # Mild strictly pre-deadline relevance weight upweighting active players
    w_all = (1.0 + 0.5 * train["p_start_shape"].fillna(0.0).to_numpy(dtype=np.float32)).astype(np.float32)

    has_split = (~late).any() and late.any()
    if has_split:
        x_tr_f, st_tr = _build_parametric_features(train.loc[~late])
        x_va_f, _ = _build_parametric_features(train.loc[late], st_tr)
        x_tr = x_tr_f[:, 1:].astype(np.float32)
        x_va = x_va_f[:, 1:].astype(np.float32)
        y_tr = train.loc[~late, model.TARGET].to_numpy(dtype=np.float32)
        y_va = train.loc[late, model.TARGET].to_numpy(dtype=np.float32)
        w_tr = w_all[~late]

    nets = []
    for s in tuple(seeds[:2]):
        if has_split:
            _, best_ep = _train_mlp_one(x_tr, y_tr, w_tr, x_va, y_va, seed=int(s))
        else:
            best_ep = 12
        params, _ = _train_mlp_one(
            x_all, y_all, w_all, None, None, seed=int(s), fixed_epochs=best_ep
        )
        nets.append(params)
    return {"nets": nets, "stats": st_all}


def predict_mlp_nn(fit_obj, rows):
    x_full, _ = _build_parametric_features(rows, fit_obj["stats"])
    x = x_full[:, 1:].astype(np.float32)
    pred = np.mean([_mlp_forward(p, x)[0].astype(float) for p in fit_obj["nets"]], axis=0)
    pred = np.clip(pred, -1.0, 25.0)
    pred[absence(rows).to_numpy()] = 0.0
    return pred
