"""Evaluate, ablate, and train the next-generation FPL points ensemble (v4).

Usage:
  .venv/bin/python src/next_model.py --ablate             benchmark each expert + stack on seed group 0
  .venv/bin/python src/next_model.py --evaluate           full 4-season, 3-seed-group evaluate.py test
  .venv/bin/python src/next_model.py --evaluate --other-seeds   independent unseen seeds 9..17 check
  .venv/bin/python src/next_model.py --train              train production stack on 2020-21..2025-26 -> models/next_v4/
"""
import argparse
import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import evaluate
import model
import next_experts as experts
import next_features

CACHE_DIR = Path(model.ROOT) / "models" / "eval" / "next_cache"
MODEL_DIR = Path(model.ROOT) / "models" / "next_v4"
TRAIN_SEASONS = list(next_features.SEASONS)
EXPERT_NAMES = ("baseline", "xgb", "scoring", "lineup", "glm_ridge", "mlp_nn")
DEFAULT_SUBSET = ("baseline", "scoring", "lineup")  # "bsl": the stack chosen on 2022/23-2025/26 (frozen 2026-11-19)
PRIOR = np.array([0.20, 0.14, 0.24, 0.16, 0.14, 0.12], dtype=float)
NUM_COHORTS = 4  # 0: DEF/GK rot, 1: DEF/GK reg, 2: ATT rot, 3: ATT reg
_TRAIN_SEASONS_LOCK = threading.Lock()


def _fingerprint(columns):
    h = hashlib.md5()
    for path in (
        next_features.OUT_PKL,
        Path(experts.__file__),
        Path(__file__),
        Path(model.__file__),
        Path(model.FEATURES),
        Path(model.PLAYERS),
    ):
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    h.update(repr(columns).encode("utf-8"))
    h.update(repr(evaluate.TESTS).encode("utf-8"))
    return h.hexdigest()[:16]


def with_news(rows, base):
    chance = rows["fc_chance"].fillna(100.0).to_numpy(dtype=float) / 100.0
    out = base * chance
    out[experts.absence(rows).to_numpy()] = 0.0
    return out


def cohorts(rows):
    """4 cohorts: DEF/GK rot (0), DEF/GK reg (1), ATT rot (2), ATT reg (3)."""
    attack = ~rows["position"].isin(["GK", "DEF"])
    regular = rows["p_start_shape"].fillna(0.0).ge(0.7)
    return (2 * attack.to_numpy(dtype=int) + regular.to_numpy(dtype=int)).astype(int)


def choose_weights(x, y, relevance, prior, ridge):
    def loss(weights):
        error = y - x @ weights
        return float(np.average(error * error, weights=relevance)) + ridge * float(np.sum((weights - prior) ** 2))

    fit = minimize(
        loss, prior, method="SLSQP",
        bounds=[(0.0, 1.0)] * len(prior),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
        options={"ftol": 1e-10},
    )
    if not fit.success:
        raise ValueError(f"Cannot choose model weights: {fit.message}")
    return fit.x


def learn_weights(history, prior=PRIOR):
    """Learn cohort-specific convex weights strictly from earlier test seasons."""
    if not history:
        return np.tile(prior, (NUM_COHORTS, 1))
    x = np.concatenate([mat for _, mat in history])
    y = np.concatenate([rows[model.TARGET].to_numpy(dtype=float) for rows, _ in history])
    category = np.concatenate([cohorts(rows) for rows, _ in history])
    relevance = 1.0 + (np.maximum(x.mean(axis=1), 0.0) / 2.0) ** 2
    overall = choose_weights(x, y, relevance, prior, ridge=0.45)
    weights = []
    for cohort in range(NUM_COHORTS):
        mask = category == cohort
        if mask.sum() < 50:
            weights.append(overall)
        else:
            weights.append(choose_weights(x[mask], y[mask], relevance[mask], overall, ridge=0.65))
    return np.stack(weights)


def _resolve_subset(subset=None, prior=None):
    raw_names = DEFAULT_SUBSET if subset is None else subset
    names = tuple(s.strip() for s in raw_names if s.strip())
    if not names:
        raise ValueError("Empty expert subset specified.")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate expert(s) in subset: {names}")
    bad = [n for n in names if n not in EXPERT_NAMES]
    if bad:
        raise ValueError(f"Unknown expert(s) in subset: {bad}. Valid: {EXPERT_NAMES}")
    idx = [EXPERT_NAMES.index(n) for n in names]
    if prior is None:
        p_vec = PRIOR[idx].copy()
    else:
        p_vec = np.asarray(prior, dtype=float)

    if p_vec.ndim != 1 or len(p_vec) != len(names):
        raise ValueError(f"prior length ({p_vec.shape}) must match number of experts ({len(names)}).")
    if not np.all(np.isfinite(p_vec)) or np.any(p_vec < 0.0):
        raise ValueError(f"prior weights must be finite and non-negative, got {p_vec.tolist()}")
    total = float(p_vec.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"prior weights must have a finite positive sum, got {total}")
    p_vec = p_vec / total
    return names, p_vec


def _load_aligned_extra(data):
    if not next_features.OUT_PKL.exists():
        raise FileNotFoundError(f"{next_features.OUT_PKL} not found; run src/next_features.py first.")
    extra_df = pd.read_pickle(next_features.OUT_PKL)
    key = ["season", "gw", "fixture", "element"]
    for k in key:
        if not np.array_equal(data[k].to_numpy(), extra_df[k].to_numpy()):
            raise ValueError(f"next_features.pkl alignment mismatch on column {k}")
    extra_cols = [c for c in extra_df.columns if c not in key]
    extra = extra_df[extra_cols].set_axis(data.index)
    return extra, extra_cols


class Backtest:
    def __init__(self, data, base_columns):
        extra, extra_cols = _load_aligned_extra(data)
        if "fc_in_pool" not in extra_cols:
            raise ValueError(
                f"{next_features.OUT_PKL} is missing required column 'fc_in_pool' (stale feature cache); "
                "rebuild it by running src/next_features.py."
            )
        self.columns = experts.select_columns(base_columns, extra_cols)
        self.inputs = experts.targets(data.join(extra))
        self.train_by_season = dict(evaluate.TESTS)
        self.fp = _fingerprint(self.columns)

    def _single_expert(self, exp_name, season, seeds):
        """Fit or load a single expert forecast (N,) for (exp_name, season, seeds)."""
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        seed_tag = "det" if exp_name == "glm_ridge" else "-".join(map(str, seeds))
        cache_path = CACHE_DIR / f"expv4_{exp_name}_{season}_s{seed_tag}_{self.fp}.npz"
        rows = self.inputs.loc[self.inputs["season"].eq(season)]
        if cache_path.exists():
            saved = np.load(cache_path)
            if (
                np.array_equal(saved["fixture"], rows["fixture"].to_numpy())
                and np.array_equal(saved["element"], rows["element"].to_numpy())
            ):
                return saved["pred"]

        seasons = self.train_by_season[season]
        train = self.inputs.loc[self.inputs["season"].isin(seasons)]
        t0 = time.monotonic()
        with _TRAIN_SEASONS_LOCK, evaluate.train_seasons(seasons):
            if exp_name == "xgb":
                fit_obj = experts.fit_xgb(train, self.columns, seeds=seeds)
                pred = experts.predict_xgb(fit_obj, rows, self.columns)
            elif exp_name == "scoring":
                sc_fit, sc_set = experts.fit_scoring(train, self.columns, seeds=seeds)
                pred = experts.predict_scoring(sc_fit, sc_set, rows, self.columns)
            elif exp_name == "lineup":
                fit_obj = experts.fit_lineup(train, self.columns, seeds=seeds)
                pred = experts.predict_lineup(fit_obj, rows, self.columns)
            elif exp_name == "glm_ridge":
                fit_obj = experts.fit_glm_ridge(train)
                pred = experts.predict_glm_ridge(fit_obj, rows)
            elif exp_name == "mlp_nn":
                fit_obj = experts.fit_mlp_nn(train, seeds=seeds)
                pred = experts.predict_mlp_nn(fit_obj, rows)
            else:
                raise ValueError(f"Unknown expert: {exp_name}")
        dt = time.monotonic() - t0
        print(f"  [cache] {exp_name:10s} {season} s={seed_tag} ({dt:.1f}s)", flush=True)

        pred = np.asarray(pred, dtype=float)
        tmp = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
        np.savez(
            tmp,
            pred=pred,
            fixture=rows["fixture"].to_numpy(),
            element=rows["element"].to_numpy(),
        )
        os.replace(tmp, cache_path)
        return pred

    def matrix(self, rows, baseline, seeds, names=EXPERT_NAMES):
        season = rows["season"].iloc[0]
        expected = self.inputs.loc[self.inputs["season"].eq(season)]
        for key in experts.PLAYER_KEY:
            if not np.array_equal(rows[key].to_numpy(), expected[key].to_numpy()):
                raise ValueError(f"The rows for {season} have a different order")
        cols = []
        for name in names:
            if name == "baseline":
                cols.append(with_news(expected, baseline))
            else:
                cols.append(self._single_expert(name, season, seeds))
        return np.column_stack(cols)

    def make_candidate(self, subset=None, prior=None):
        """Return an evaluate.py candidate using either all experts or a named subset."""
        names, p_vec = _resolve_subset(subset, prior=prior)

        def candidate(data, train, rows, columns, seeds, base, history):
            mat = self.matrix(rows, base, seeds, names=names)
            if len(names) == 1:
                return mat[:, 0]
            if not history:
                return mat @ p_vec
            past = [(r, self.matrix(r, b, seeds, names=names)) for r, b in history.values()]
            weights = learn_weights(past, prior=p_vec)
            return np.sum(mat * weights[cohorts(rows)], axis=1)

        return candidate


def train_and_save(subset=None, prior=None, seeds=model.SEEDS, directory=MODEL_DIR):
    """Train the chosen v4 stack on 2020-21..2025-26 (never touching 2026-27) and save."""
    names, p_vec = _resolve_subset(subset, prior=prior)
    data, base_cols = evaluate.load()
    if data["season"].ge(evaluate.LOCKED).any():
        raise ValueError(f"Locked season {evaluate.LOCKED} must never enter training data.")
    data = data.loc[data["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    study = Backtest(data, base_cols)

    if len(names) == 1:
        weights = np.ones((NUM_COHORTS, 1), dtype=float)
    else:
        fp_base = evaluate.fingerprint()
        past = []
        for season, _ in evaluate.TESTS:
            rows_s = evaluate.season_rows(data, season)
            base_s = evaluate.baseline(data, base_cols, season, seeds, fp_base)
            past.append((rows_s, study.matrix(rows_s, base_s, seeds, names=names)))
        weights = learn_weights(past, prior=p_vec)

    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    artifact_subdir = f"v_{run_id}"
    art_dir = out_dir / artifact_subdir
    art_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    train_df = study.inputs
    cols = study.columns

    print(f"Training next_v4 stack {list(names)} on {TRAIN_SEASONS} ({len(train_df)} rows, {len(cols)} cols)...", flush=True)
    with _TRAIN_SEASONS_LOCK, evaluate.train_seasons(TRAIN_SEASONS):
        for name in names:
            t0 = time.monotonic()
            if name == "baseline":
                ones = model.one_part_ensemble(train_df, base_cols, seeds=seeds)
                comp = model.component_model(train_df, base_cols, seed=seeds[0])
                one_files = []
                for i, (m, _) in enumerate(ones):
                    fname = f"baseline_one_part_seed{i}.txt"
                    m.save_model(str(art_dir / fname))
                    one_files.append(fname)
                comp_files = {}
                for k, m in comp.items():
                    fname = f"baseline_comp_{k}.txt"
                    m.save_model(str(art_dir / fname))
                    comp_files[k] = fname
                artifacts[name] = {"one_part": one_files, "components": comp_files}
            elif name == "xgb":
                boosters = experts.fit_xgb(train_df, cols, seeds=seeds)
                files = []
                for i, b in enumerate(boosters):
                    fname = f"xgb_seed{i}.json"
                    b.save_model(str(art_dir / fname))
                    files.append(fname)
                artifacts[name] = {
                    "files": files,
                    "feature_names": list(boosters[0].feature_names or []),
                }
            elif name == "scoring":
                sc_fit, sc_set = experts.fit_scoring(train_df, cols, seeds=seeds)
                sub_files = {}
                for key in ("minutes", "saves", "remaining", "defence", "open_goals", "assists"):
                    sub_files[key] = []
                    for i, m in enumerate(sc_fit[key]):
                        fname = f"scoring_{key}_seed{i}.txt"
                        m.save_model(str(art_dir / fname))
                        sub_files[key].append(fname)
                artifacts[name] = {
                    "models": sub_files,
                    "min_inputs": list(sc_fit["min_inputs"]),
                    "settings": sc_set,
                }
            elif name == "lineup":
                lu_fit = experts.fit_lineup(train_df, cols, seeds=seeds)
                sub_files = {}
                for key in ("start", "start_pts", "bench_pts"):
                    sub_files[key] = []
                    for i, m in enumerate(lu_fit[key]):
                        fname = f"lineup_{key}_seed{i}.txt"
                        m.save_model(str(art_dir / fname))
                        sub_files[key].append(fname)
                artifacts[name] = {
                    "models": sub_files,
                    "min_inputs": list(lu_fit["min_inputs"]),
                }
            elif name == "glm_ridge":
                glm_fit = experts.fit_glm_ridge(train_df)
                fname = "glm_ridge.npz"
                med, mu, sd = glm_fit["stats"]
                tmp_npz = art_dir / f"{fname}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
                np.savez(
                    tmp_npz,
                    beta=glm_fit["beta"],
                    med=med,
                    mu=mu,
                    sd=sd,
                    alpha=np.array([glm_fit["alpha"]], dtype=float),
                )
                os.replace(tmp_npz, art_dir / fname)
                artifacts[name] = {"file": fname, "alpha": float(glm_fit["alpha"])}
            elif name == "mlp_nn":
                mlp_fit = experts.fit_mlp_nn(train_df, seeds=seeds)
                fname = "mlp_nn.npz"
                med, mu, sd = mlp_fit["stats"]
                payload = {"med": med, "mu": mu, "sd": sd}
                for i, net in enumerate(mlp_fit["nets"]):
                    for k, arr in net.items():
                        payload[f"net{i}_{k}"] = arr
                tmp_npz = art_dir / f"{fname}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
                np.savez(tmp_npz, **payload)
                os.replace(tmp_npz, art_dir / fname)
                artifacts[name] = {"file": fname, "n_nets": len(mlp_fit["nets"])}
            print(f"  [train] {name:10s} ({time.monotonic() - t0:.1f}s)", flush=True)

    manifest = {
        "version": "next_v4",
        "artifact_subdir": artifact_subdir,
        "train_seasons": TRAIN_SEASONS,
        "seeds": list(map(int, seeds)),
        "names": list(names),
        "weights": weights.tolist(),
        "prior": p_vec.tolist(),
        "base_columns": list(base_cols),
        "columns": list(cols),
        "artifacts": artifacts,
    }
    tmp_json = out_dir / f"manifest.{os.getpid()}.{threading.get_ident()}.tmp.json"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp_json, out_dir / "manifest.json")
    print(f"Saved production stack to {out_dir} ({artifact_subdir})")
    return out_dir


def load_saved(directory=MODEL_DIR):
    """Load the saved v4 ensemble bundle from `directory`."""
    in_dir = Path(directory)
    with open(in_dir / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    art_dir = in_dir / (manifest.get("artifact_subdir") or "")

    models = {}
    for name, art in manifest["artifacts"].items():
        if name == "baseline":
            models[name] = {
                "one_part": [lgb.Booster(model_file=str(art_dir / p)) for p in art["one_part"]],
                "components": {k: lgb.Booster(model_file=str(art_dir / p)) for k, p in art["components"].items()},
            }
        elif name == "xgb":
            import xgboost as xgb
            boosters = []
            for p in art["files"]:
                b = xgb.Booster()
                b.load_model(str(art_dir / p))
                if b.feature_names is None and art.get("feature_names"):
                    b.feature_names = list(art["feature_names"])
                boosters.append(b)
            models[name] = boosters
        elif name == "scoring":
            fit_obj = {
                k: [lgb.Booster(model_file=str(art_dir / p)) for p in paths]
                for k, paths in art["models"].items()
            }
            fit_obj["min_inputs"] = list(art["min_inputs"])
            models[name] = (fit_obj, art["settings"])
        elif name == "lineup":
            fit_obj = {
                k: [lgb.Booster(model_file=str(art_dir / p)) for p in paths]
                for k, paths in art["models"].items()
            }
            fit_obj["min_inputs"] = list(art["min_inputs"])
            models[name] = fit_obj
        elif name == "glm_ridge":
            with np.load(art_dir / art["file"]) as z:
                models[name] = {
                    "beta": z["beta"],
                    "stats": (z["med"], z["mu"], z["sd"]),
                    "alpha": float(z["alpha"][0]),
                }
        elif name == "mlp_nn":
            with np.load(art_dir / art["file"]) as z:
                nets = [
                    {k: z[f"net{i}_{k}"] for k in ("W1", "b1", "W2", "b2", "W3", "b3", "Ws")}
                    for i in range(int(art["n_nets"]))
                ]
                models[name] = {
                    "nets": nets,
                    "stats": (z["med"], z["mu"], z["sd"]),
                }
        else:
            raise ValueError(f"Unknown saved expert in manifest: {name}")

    return {
        "version": manifest["version"],
        "names": tuple(manifest["names"]),
        "weights": np.asarray(manifest["weights"], dtype=float),
        "base_columns": list(manifest["base_columns"]),
        "columns": list(manifest["columns"]),
        "models": models,
    }


def predict_points(rows, bundle=None, directory=MODEL_DIR):
    """Predict pre-deadline expected FPL points (already news-adjusted) for `rows`."""
    if bundle is None:
        bundle = load_saved(directory)

    df = experts.goal_rates(rows) if ("attack" not in rows.columns or "against" not in rows.columns) else rows.copy()
    if not isinstance(df["position"].dtype, pd.CategoricalDtype):
        df["position"] = df["position"].astype("category")
    if "fc_status" in df.columns and not isinstance(df["fc_status"].dtype, pd.CategoricalDtype):
        df["fc_status"] = pd.Categorical(df["fc_status"], categories=next_features.STATUS)

    names = bundle["names"]
    base_cols = bundle["base_columns"]
    cols = bundle["columns"]
    models = bundle["models"]

    preds = []
    for name in names:
        if name == "baseline":
            b_mod = models["baseline"]
            one_part = np.mean([m.predict(df[base_cols]) for m in b_mod["one_part"]], axis=0)
            comp = model.predict_component(b_mod["components"], df, base_cols)
            raw_base = model.BLEND_WEIGHT * one_part + (1.0 - model.BLEND_WEIGHT) * comp
            preds.append(with_news(df, raw_base))
        elif name == "xgb":
            preds.append(experts.predict_xgb(models["xgb"], df, cols))
        elif name == "scoring":
            sc_fit, sc_set = models["scoring"]
            preds.append(experts.predict_scoring(sc_fit, sc_set, df, cols))
        elif name == "lineup":
            preds.append(experts.predict_lineup(models["lineup"], df, cols))
        elif name == "glm_ridge":
            preds.append(experts.predict_glm_ridge(models["glm_ridge"], df))
        elif name == "mlp_nn":
            preds.append(experts.predict_mlp_nn(models["mlp_nn"], df))
        else:
            raise ValueError(f"Unknown expert: {name}")

    mat = np.column_stack(preds)
    if len(names) == 1:
        pred = mat[:, 0]
    else:
        pred = np.sum(mat * bundle["weights"][cohorts(df)], axis=1)
    pred[experts.absence(df).to_numpy()] = 0.0
    return pred


def main():
    parser = argparse.ArgumentParser(description="Evaluate, ablate, and train the next-gen FPL model (v4).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ablate", action="store_true", help="evaluate each expert + full stack on seed group 0")
    mode.add_argument("--evaluate", action="store_true", help="full 4-season, 3-seed-group evaluate.py run")
    mode.add_argument("--train", action="store_true", help="train production stack on 2020-21..2025-26 and save")
    parser.add_argument("--other-seeds", action="store_true", help="use independent unseen seeds 9..17")
    parser.add_argument("--name", default="next_v4_stack", help="evaluation output name")
    parser.add_argument("--subset", default=None, help="comma-separated subset of EXPERT_NAMES")
    parser.add_argument("--groups", default=None, help="comma-separated seed group indices (e.g. 0 or 0,1,2)")
    parser.add_argument("--dir", default=str(MODEL_DIR), help="output directory for --train (default models/next_v4/)")
    args = parser.parse_args()

    subset = [s.strip() for s in args.subset.split(",") if s.strip()] if args.subset else None
    if subset is not None:
        _resolve_subset(subset)
    groups = tuple(int(g) for g in args.groups.split(",")) if args.groups else None

    if args.train:
        seeds = evaluate.AA_GROUPS[0] if args.other_seeds else model.SEEDS
        if groups is not None:
            seed_pool = evaluate.AA_GROUPS if args.other_seeds else evaluate.GROUPS
            seeds = seed_pool[groups[0]]
        train_and_save(subset=subset, seeds=seeds, directory=args.dir)
        return

    data, base_cols = evaluate.load()
    study = Backtest(data, base_cols)

    groups_saved = evaluate.GROUPS
    try:
        if args.other_seeds:
            evaluate.GROUPS = evaluate.AA_GROUPS
        if args.ablate:
            suffix = "_alt" if args.other_seeds else ""
            g_use = groups if groups is not None else (0,)
            g_tag = "g" + "".join(map(str, g_use))
            exp_list = subset if subset else DEFAULT_SUBSET
            for exp_name in exp_list:
                evaluate.evaluate(
                    f"next_v4_{exp_name}_{g_tag}{suffix}",
                    study.make_candidate(subset=[exp_name]),
                    "top20",
                    groups=g_use,
                    news_after=False,
                )
            if len(exp_list) > 1:
                evaluate.evaluate(
                    f"{args.name}_{g_tag}{suffix}",
                    study.make_candidate(subset=subset),
                    "top20",
                    groups=g_use,
                    news_after=False,
                )
            return

        run_name = f"{args.name}_alt" if args.other_seeds else args.name
        g_use = groups if groups is not None else (0, 1, 2)
        ok = evaluate.evaluate(
            run_name,
            study.make_candidate(subset=subset),
            "top20",
            groups=g_use,
            news_after=False,
        )
        full_run = set(g_use) == {0, 1, 2}
        raise SystemExit(0 if (ok and full_run) else 1)
    finally:
        evaluate.GROUPS = groups_saved


if __name__ == "__main__":
    main()
