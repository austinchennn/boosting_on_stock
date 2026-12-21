"""
调优实验：任务一（LightGBM 回归）的防过拟合调参，以及几组对照实验。

阶段：
  1. baselines   默认参数基线（有/无横截面 Z-score）+ XGBoost 对照，含训练耗时
  2. leak_demo   随机切分 vs 时间切分，演示随机切分造成的 IC 虚高
  3. tune        Optuna(TPE) + 扩展窗口滚动验证（折间留 5 个交易日隔离带）+ early stopping
  4. final       最优参数在 2016–2022 全量重训，2023–2026 样本外只评估一次
  5. task2       三分类：class_weight 与打分方式的对照

运行（项目根目录）：
    PYTHONPATH=. python backend/tuning/run_tuning.py --trials 40 --timeout 3000
结果写入 outputs/tuning/。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "baseline_regression_model"))

from data_handler import DataProcessor  # noqa: E402
from main_task1 import _select_feature_columns  # noqa: E402

DATA_PATH = ROOT / "final_dataset_with_time_features" / "final_dataset_with_time_features.parquet"
OUT_DIR = ROOT / "outputs" / "tuning"
TARGET = "y_ret_5"
HORIZON = 5          # 标签跨度（交易日），也是折间隔离带长度
N_THREADS = 16
SEED = 42

RESULTS: dict = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_results() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False, default=float))


# ── 评估 ─────────────────────────────────────────────────────────────────────

def cs_eval(dates, pred, y) -> dict:
    """按交易日横截面评估：Rank IC / ICIR / Top-Bottom 10% 多空 / 命中率。"""
    df = pd.DataFrame({"date": np.asarray(dates), "p": np.asarray(pred, dtype=float), "y": np.asarray(y, dtype=float)})
    g = df.groupby("date", sort=True)
    df["pr"] = g["p"].rank()
    df["yr"] = g["y"].rank()
    ic = df.groupby("date", sort=True)[["pr", "yr"]].apply(lambda x: x["pr"].corr(x["yr"])).dropna()
    pct = g["p"].rank(pct=True, method="first")
    top10, bot10, top5 = pct > 0.9, pct <= 0.1, pct > 0.95
    ls = (df[top10].groupby("date")["y"].mean() - df[bot10].groupby("date")["y"].mean()).dropna()
    return {
        "rank_ic": float(ic.mean()),
        "icir_daily": float(ic.mean() / ic.std(ddof=1)),
        "ic_positive_ratio": float((ic > 0).mean()),
        "ls_mean_5d": float(ls.mean()),
        # y 是 5 日收益且逐日重叠：年化 = 日均 5 日多空收益 × 252/5，未扣交易成本
        "ls_annualized": float(ls.mean() * 252 / HORIZON),
        "hit_top10": float((df.loc[top10, "y"] > 0).mean()),
        "hit_top5": float((df.loc[top5, "y"] > 0).mean()),
        "base_up_rate": float((df["y"] > 0).mean()),
        "n_days": int(len(ic)),
    }


def transform_label(dates: pd.Series, y: pd.Series, kind: str) -> np.ndarray:
    """训练标签变换，只用当日横截面信息。"""
    if kind == "raw":
        return y.to_numpy(dtype=np.float32)
    g = y.groupby(dates.to_numpy())
    if kind == "zscore":
        z = (y - g.transform("mean")) / g.transform("std")
        return z.clip(-5, 5).fillna(0).to_numpy(dtype=np.float32)
    if kind == "rank":
        return (g.rank(pct=True) - 0.5).to_numpy(dtype=np.float32)
    raise ValueError(kind)


# ── 数据 ─────────────────────────────────────────────────────────────────────

def load(smoke: bool = False):
    log("加载数据 ...")
    proc = DataProcessor(str(DATA_PATH))
    full = proc.load_data()
    if smoke:  # 冒烟测试：只保留约 5% 的股票
        stocks = np.sort(full["stock"].unique())[::20]
        full = full[full["stock"].isin(stocks)].reset_index(drop=True)
    train_raw, test_raw = proc.split_data_by_time(full)
    del full
    feats = _select_feature_columns(train_raw)
    log(f"特征数 {len(feats)}: {feats}")
    train_z = proc.cross_sectional_zscore(train_raw, feats)
    test_z = proc.cross_sectional_zscore(test_raw, feats)
    need = feats + [TARGET]
    keep_tr = train_z[need].notna().all(axis=1)
    keep_te = test_z[need].notna().all(axis=1)
    out = {}
    for name, df, keep in [("train_raw", train_raw, keep_tr), ("train_z", train_z, keep_tr),
                           ("test_raw", test_raw, keep_te), ("test_z", test_z, keep_te)]:
        d = df.loc[keep, ["date", "stock", TARGET] + feats].reset_index(drop=True)
        d[feats] = d[feats].astype(np.float32)
        out[name] = d
    log(f"训练 {len(out['train_z']):,} 行 | 测试 {len(out['test_z']):,} 行")
    RESULTS["data"] = {"n_train": len(out["train_z"]), "n_test": len(out["test_z"]), "n_features": len(feats),
                       "features": feats}
    return out, feats


# ── 1. 基线 ──────────────────────────────────────────────────────────────────

LGB_DEFAULT = dict(objective="regression", learning_rate=0.05, n_estimators=300, num_leaves=31,
                   subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=N_THREADS, verbose=-1)
XGB_DEFAULT = dict(objective="reg:squarederror", learning_rate=0.05, n_estimators=300, max_depth=6,
                   subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=N_THREADS)


def fit_eval(model, tr, te, feats, y_train=None) -> dict:
    t0 = time.time()
    model.fit(tr[feats], tr[TARGET] if y_train is None else y_train)
    fit_s = time.time() - t0
    m = cs_eval(te["date"], model.predict(te[feats]), te[TARGET])
    m["fit_seconds"] = round(fit_s, 1)
    return m


def stage_baselines(data, feats):
    res = {}
    res["lgb_default_no_zscore"] = fit_eval(lgb.LGBMRegressor(**LGB_DEFAULT), data["train_raw"], data["test_raw"], feats)
    log(f"LGB 默认/无Z-score: {res['lgb_default_no_zscore']}")
    res["lgb_default_zscore"] = fit_eval(lgb.LGBMRegressor(**LGB_DEFAULT), data["train_z"], data["test_z"], feats)
    log(f"LGB 默认/Z-score（仓库现状）: {res['lgb_default_zscore']}")
    # XGBoost 对照放在独立进程（见 xgb_baseline.py 的说明）
    import subprocess
    cache = OUT_DIR / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    tr, te = data["train_z"], data["test_z"]
    tr[feats + [TARGET]].to_parquet(cache / "xgb_train.parquet", index=False)
    te[feats].to_parquet(cache / "xgb_test.parquet", index=False)
    subprocess.run([sys.executable, str(Path(__file__).with_name("xgb_baseline.py")), str(cache)], check=True)
    m = cs_eval(te["date"], np.load(cache / "xgb_pred.npy"), te[TARGET])
    m["fit_seconds"] = float((cache / "xgb_fit_seconds.txt").read_text())
    res["xgb_default_zscore"] = m
    log(f"XGB 默认/Z-score: {m}")
    for f in cache.iterdir():
        f.unlink()
    cache.rmdir()
    RESULTS["baselines_test"] = res
    save_results()


# ── 2. 随机切分 vs 时间切分 ──────────────────────────────────────────────────

def purged_split(df: pd.DataFrame, val_year: int):
    """训练 = val_year 之前的日期，去掉最后 HORIZON 个交易日；验证 = val_year 全年。"""
    years = df["date"].dt.year
    val_mask = (years == val_year).to_numpy()
    prior_dates = np.sort(df.loc[years < val_year, "date"].unique())
    cutoff = prior_dates[-HORIZON - 1]
    tr_mask = (df["date"] <= cutoff).to_numpy()
    return tr_mask, val_mask


def stage_leak_demo(data, feats):
    df = data["train_z"]
    rng = np.random.default_rng(SEED)
    rand_val = rng.random(len(df)) < 0.2
    m = lgb.LGBMRegressor(**LGB_DEFAULT).fit(df.loc[~rand_val, feats], df.loc[~rand_val, TARGET])
    v = df.loc[rand_val]
    random_split = cs_eval(v["date"], m.predict(v[feats]), v[TARGET])

    tr_mask, val_mask = purged_split(df, 2022)
    m = lgb.LGBMRegressor(**LGB_DEFAULT).fit(df.loc[tr_mask, feats], df.loc[tr_mask, TARGET])
    v = df.loc[val_mask]
    time_split = cs_eval(v["date"], m.predict(v[feats]), v[TARGET])
    RESULTS["leak_demo"] = {"random_80_20_rows": random_split, "time_split_val_2022_purged": time_split}
    log(f"随机切分 IC={random_split['rank_ic']:.4f} | 时间切分 IC={time_split['rank_ic']:.4f}")
    save_results()


# ── 3. Optuna 调参 ───────────────────────────────────────────────────────────

class Fold:
    def __init__(self, df, feats, val_year):
        tr_mask, val_mask = purged_split(df, val_year)
        self.val_year = val_year
        self.tr_dates = df.loc[tr_mask, "date"].reset_index(drop=True)
        self.tr_y = df.loc[tr_mask, TARGET].reset_index(drop=True)
        self.X_val = df.loc[val_mask, feats].to_numpy()
        self.val_dates = df.loc[val_mask, "date"].to_numpy()
        self.val_y = df.loc[val_mask, TARGET].to_numpy()
        ds_params = dict(max_bin=63, feature_pre_filter=False, verbose=-1)
        self.dtrain = lgb.Dataset(df.loc[tr_mask, feats].to_numpy(), params=ds_params, free_raw_data=True)
        self.dtrain.construct()
        self.dval = lgb.Dataset(self.X_val, reference=self.dtrain, label=np.zeros(len(self.X_val), dtype=np.float32))
        self.dval.construct()
        self.labels = {k: transform_label(self.tr_dates, self.tr_y, k) for k in ("raw", "zscore", "rank")}
        # early stopping 用的验证指标：按日相关系数的均值（标签侧取当日排名并标准化）
        vd = pd.Series(self.val_y).groupby(self.val_dates)
        r = vd.rank()
        self._yt = ((r - vd.transform(lambda s: s.rank().mean())) / vd.transform(lambda s: s.rank().std(ddof=0))).to_numpy()
        self._starts = np.flatnonzero(np.r_[True, self.val_dates[1:] != self.val_dates[:-1]])
        self._n = np.diff(np.r_[self._starts, len(self.val_dates)])
        log(f"fold val={val_year}: train {tr_mask.sum():,} / val {val_mask.sum():,}")

    def feval(self, preds, _):
        s1 = np.add.reduceat(preds, self._starts) / self._n
        s2 = np.add.reduceat(preds * preds, self._starts) / self._n
        cov = np.add.reduceat(preds * self._yt, self._starts) / self._n
        std = np.sqrt(np.clip(s2 - s1 * s1, 0, None))
        ic = np.where(std > 1e-12, cov / np.where(std > 1e-12, std, 1), 0.0)
        return "daily_ic", float(ic.mean()), True


def run_cv(folds, params: dict, label_kind: str, lr: float, max_rounds: int, patience: int, trial=None):
    p = dict(objective="regression", metric="None", learning_rate=lr, num_threads=N_THREADS, verbose=-1,
             seed=SEED, bagging_freq=1, **params)
    ics, icirs, iters = [], [], []
    for i, f in enumerate(folds):
        f.dtrain.set_label(f.labels[label_kind])
        booster = lgb.train(p, f.dtrain, num_boost_round=max_rounds, valid_sets=[f.dval], feval=f.feval,
                            callbacks=[lgb.early_stopping(patience, verbose=False)])
        it = booster.best_iteration or max_rounds
        m = cs_eval(f.val_dates, booster.predict(f.X_val, num_iteration=it), f.val_y)
        ics.append(m["rank_ic"]); icirs.append(m["icir_daily"]); iters.append(it)
        if trial is not None:
            trial.report(float(np.mean(ics)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return {"cv_rank_ic": float(np.mean(ics)), "cv_icir": float(np.mean(icirs)), "fold_rank_ic": ics,
            "fold_icir": icirs, "best_iters": iters}


def to_lgb_params(t: dict) -> dict:
    return dict(num_leaves=t["num_leaves"], max_depth=t["max_depth"], min_data_in_leaf=t["min_child_samples"],
                lambda_l1=t["reg_alpha"], lambda_l2=t["reg_lambda"], feature_fraction=t["colsample_bytree"],
                bagging_fraction=t["subsample"])


def stage_tune(data, feats, n_trials, timeout):
    df = data["train_z"]
    folds = [Fold(df, feats, y) for y in (2020, 2021, 2022)]
    search_lr, max_rounds, patience = 0.1, 600, 40

    default_like = dict(num_leaves=31, max_depth=-1, min_data_in_leaf=20, lambda_l1=0.0, lambda_l2=0.0,
                        feature_fraction=0.8, bagging_fraction=0.8)
    cv_default = run_cv(folds, default_like, "raw", search_lr, max_rounds, patience)
    log(f"CV 默认参数: {cv_default}")
    RESULTS["cv_default"] = cv_default
    save_results()

    def objective(trial: optuna.Trial) -> float:
        t = dict(
            num_leaves=trial.suggest_int("num_leaves", 7, 127, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 9),
            min_child_samples=trial.suggest_int("min_child_samples", 100, 5000, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 100.0, log=True),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
        )
        label_kind = trial.suggest_categorical("label", ["raw", "zscore", "rank"])
        r = run_cv(folds, to_lgb_params(t), label_kind, search_lr, max_rounds, patience, trial)
        for k, v in r.items():
            trial.set_user_attr(k, v)
        log(f"trial {trial.number}: IC={r['cv_rank_ic']:.4f} ICIR={r['cv_icir']:.3f} iters={r['best_iters']} {trial.params}")
        return r["cv_rank_ic"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=0))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)

    study.trials_dataframe().to_csv(OUT_DIR / "optuna_trials.csv", index=False)
    best = study.best_trial
    try:
        importances = optuna.importance.get_param_importances(study)
    except Exception as e:  # noqa: BLE001
        importances = {"error": str(e)}
    RESULTS["tuning"] = {
        "n_trials_total": len(study.trials),
        "n_trials_complete": sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
        "n_trials_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
        "search_lr": search_lr, "best_params": best.params, "best_cv": best.user_attrs,
        "param_importance": importances,
    }
    log(f"最优: {best.params} | {best.user_attrs}")
    save_results()
    del folds
    return best


# ── 4. 最终样本外评估 ────────────────────────────────────────────────────────

def stage_final(data, feats, best):
    tr, te = data["train_z"], data["test_z"]
    bp = dict(best.params)
    label_kind = bp.pop("label")
    final_lr = 0.05
    # 搜索时 lr=0.1；最终 lr 减半，树数按 2 倍折算，再乘 1.1 补偿训练集变大
    n_estimators = int(round(np.mean(best.user_attrs["best_iters"]) * 2 * 1.1))
    sk_params = dict(objective="regression", learning_rate=final_lr, n_estimators=n_estimators,
                     num_leaves=bp["num_leaves"], max_depth=bp["max_depth"],
                     min_child_samples=bp["min_child_samples"], reg_alpha=bp["reg_alpha"],
                     reg_lambda=bp["reg_lambda"], colsample_bytree=bp["colsample_bytree"],
                     subsample=bp["subsample"], subsample_freq=1, max_bin=63,
                     random_state=SEED, n_jobs=N_THREADS, verbose=-1)
    y_train = transform_label(tr["date"], tr[TARGET], label_kind)
    model = lgb.LGBMRegressor(**sk_params)
    metrics = fit_eval(model, tr, te, feats, y_train=y_train)
    by_year = {}
    pred = model.predict(te[feats])
    for yr, idx in te.groupby(te["date"].dt.year).indices.items():
        by_year[int(yr)] = cs_eval(te["date"].to_numpy()[idx], pred[idx], te[TARGET].to_numpy()[idx])
    gain = pd.Series(model.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
    RESULTS["final_test"] = {"params": {k: v for k, v in sk_params.items() if k not in ("n_jobs", "verbose")},
                             "label_transform": label_kind, "metrics": metrics, "by_year": by_year,
                             "top_features_gain_share": (gain / gain.sum()).head(10).round(4).to_dict()}
    (OUT_DIR / "best_params.json").write_text(json.dumps(
        {"label_transform": label_kind, **RESULTS["final_test"]["params"]}, indent=2))
    log(f"调优后样本外: {metrics}")
    save_results()


# ── 5. 任务二对照 ────────────────────────────────────────────────────────────

def stage_task2():
    # 两个任务目录里有同名模块（evaluator / model_trainer），这里按文件路径加载任务二的
    import importlib.util

    def _load(name):
        path = ROOT / "backend" / "situation_awareness_classification_model" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"task2_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    SituationDataProcessor = _load("data_processor").SituationDataProcessor
    SituationEvaluator = _load("evaluator").SituationEvaluator

    cols = ["date", "ticker", "r_past_10", "r_future_5", "ret_5d", "ret_10d", "bias_60", "roc_20"]
    df = pd.read_parquet(DATA_PATH, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    proc = SituationDataProcessor()
    df = proc.feature_engineering(proc.construct_labels(df))
    feats = proc.core_features
    df = proc.apply_preprocessing(df, feats)
    tr, te = proc.split_data_by_time(df)
    ev = SituationEvaluator()
    base = {f"share_label_{k}": float(v) for k, v in te["label"].value_counts(normalize=True).sort_index().items()}
    res = {"test_label_distribution": base, "features": feats}
    common = dict(objective="multiclass", num_class=3, n_jobs=N_THREADS, verbose=-1, random_state=SEED)
    for name, extra in [("no_class_weight", {}), ("balanced", {"class_weight": "balanced"})]:
        model = lgb.LGBMClassifier(**common, **extra).fit(tr[feats], tr["label"])
        probs = model.predict_proba(te[feats])
        out = te[["date", "ticker", "label", "r_future_5"]].copy()
        out["prob_1"], out["prob_2"] = probs[:, 1], probs[:, 2]
        out["score"] = ev.calculate_custom_score(out)
        hard = probs.argmax(axis=1)
        pred1, true1 = hard == 1, (out["label"] == 1).to_numpy()
        m = {
            "argmax_pred_share": {str(k): float((hard == k).mean()) for k in (0, 1, 2)},
            "argmax_precision_early_rise": float(true1[pred1].mean()) if pred1.any() else None,
            "argmax_recall_early_rise": float(pred1[true1].mean()),
        }
        for k, v in ev.evaluate_precision(out, [0.05, 0.1]).items():
            m[k] = float(v)
        valid = out.dropna(subset=["r_future_5"])
        m["score_rank_ic"] = cs_eval(valid["date"], valid["score"], valid["r_future_5"])["rank_ic"]
        res[name] = m
        log(f"任务二 {name}: {m}")
    RESULTS["task2_test"] = res
    save_results()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--timeout", type=int, default=3000, help="Optuna 搜索时间上限（秒）")
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--smoke", action="store_true", help="用约 5%% 的股票快速跑通全流程")
    args = ap.parse_args()
    if args.smoke:
        global OUT_DIR
        OUT_DIR = OUT_DIR.parent / "tuning_smoke"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    data, feats = load(args.smoke)

    if "baselines" not in args.skip:
        stage_baselines(data, feats)
    if "leak" not in args.skip:
        stage_leak_demo(data, feats)
    data.pop("train_raw"); data.pop("test_raw")
    best = stage_tune(data, feats, args.trials, args.timeout)
    stage_final(data, feats, best)
    del data
    if "task2" not in args.skip:
        stage_task2()
    log("全部完成")


if __name__ == "__main__":
    main()
