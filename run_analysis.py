"""复现共享单车分析：校验数据、时序调参、独立测试和结果解释。

运行 python run_analysis.py。参数与预处理只在开发期拟合，测试期不选模。
默认输出为 outputs/ 和 data/processed/；不会改写依赖锁文件。
"""
from pathlib import Path
from dataclasses import dataclass
import argparse
import importlib.metadata
import json
import platform
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from threadpoolctl import threadpool_limits
from src.data import BikeDataLoader, DataValidationError, make_features, FEATURES
from src.models import model_specs, dummy_pipeline, regression_metrics
from src.plotting import draw_eda, draw_results

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data/raw/hour.csv"
SEED = 42
SCORING = "neg_root_mean_squared_error"


@dataclass
class StudyData:
    """保存同一时间划分的观测、输入矩阵和原始数据审计。"""
    full: pd.DataFrame
    dev: pd.DataFrame
    test: pd.DataFrame
    Xdev: pd.DataFrame
    Xtest: pd.DataFrame
    audit: dict


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def records(frame):
    return json.loads(frame.to_json(orient="records", force_ascii=False))


def prepare_data(path, processed):
    """调用数据类校验，再以固定日期划分；不补造小时记录。"""
    loader = BikeDataLoader(path)
    frame = loader.load()
    features = make_features(frame)
    frame["time_idx"] = features.time_idx
    mask = frame.timestamp < pd.Timestamp("2012-07-01")
    if not mask.any() or mask.all():
        raise DataValidationError("数据必须同时覆盖开发期和2012年下半年的测试期。")
    processed.mkdir(parents=True, exist_ok=True)
    frame.to_csv(processed / "clean.csv", index=False, encoding="utf-8-sig")
    exported = features.copy()
    exported.insert(0, "timestamp", frame.timestamp)
    exported["cnt"] = frame.cnt
    exported["split"] = np.where(mask, "development", "test")
    exported.to_csv(processed / "features_split.csv", index=False, encoding="utf-8-sig")
    return StudyData(frame, frame.loc[mask].reset_index(drop=True),
                     frame.loc[~mask].reset_index(drop=True), features.loc[mask].reset_index(drop=True),
                     features.loc[~mask].reset_index(drop=True), loader.audit)


def explore(data, out):
    """描述全样本质量；需求规律和图表仅使用开发期。"""
    dev, tables = data.dev, out / "tables"
    data.full.describe().to_csv(tables / "descriptive_statistics.csv", encoding="utf-8-sig")
    hourly = dev.groupby(["hr", "workingday"]).cnt.agg(["mean", "median", "count"]).reset_index()
    weather = dev.groupby("weathersit").cnt.agg(["mean", "median", "count"]).reset_index()
    monthly = dev.set_index("timestamp").resample("MS").cnt.agg(["mean", "sum", "count"]).reset_index()
    for name, frame in [("hour_workday", hourly), ("weather", weather), ("monthly", monthly)]:
        frame.to_csv(tables / f"eda_{name}.csv", index=False, encoding="utf-8-sig")
    draw_eda(dev, out / "figures")
    curves = dev.groupby(["workingday", "hr"]).cnt.mean()
    work, off = curves.loc[1], curves.loc[0]
    return {
        "target_describe_full": data.full.cnt.describe().to_dict(),
        "target_describe_dev": dev.cnt.describe().to_dict(),
        "workingday_peak": {"hour": int(work.idxmax()), "mean": float(work.max())},
        "nonworkingday_peak": {"hour": int(off.idxmax()), "mean": float(off.max())},
        "workday_hour8": float(work.loc[8]), "workday_hour17": float(work.loc[17]),
        "offday_hour8": float(off.loc[8]), "offday_hour17": float(off.loc[17]),
        "workday_mean": float(dev.loc[dev.workingday == 1, "cnt"].mean()),
        "offday_mean": float(dev.loc[dev.workingday == 0, "cnt"].mean()),
        "weather_stats": records(weather),
        "monthly": records(monthly.assign(timestamp=monthly.timestamp.astype(str))),
        "temp_atemp_corr": float(dev.temp.corr(dev.atemp)),
        "temp_cnt_corr": float(dev.temp.corr(dev.cnt)), "hum_cnt_corr": float(dev.hum.corr(dev.cnt)),
    }


def make_folds(data, out):
    """复用同一组三折扩展窗口；gap按24条观测而非自然小时计算。"""
    splits = list(TimeSeriesSplit(n_splits=3, gap=24).split(data.Xdev))
    folds = []
    for number, (train, valid) in enumerate(splits, 1):
        start, end = data.dev.timestamp.iloc[valid[0]], data.dev.timestamp.iloc[train[-1]]
        folds.append({"fold": number, "train_n": len(train), "val_n": len(valid), "gap_records": 24,
                      "train_start": str(data.dev.timestamp.iloc[train[0]]), "train_end": str(end),
                      "val_start": str(start), "val_end": str(data.dev.timestamp.iloc[valid[-1]]),
                      "train_end_to_val_start_hours": (start - end).total_seconds() / 3600})
    pd.DataFrame(folds).to_csv(out / "tables/cv_folds.csv", index=False)
    return splits, folds


def fit_candidates(data, splits, out):
    """只接触开发期：13个参数候选各拟合三折，并自动在完整开发集重拟合。"""
    fitted, tuning, results = {}, [], []
    baseline = dummy_pipeline()
    tick = time.perf_counter()
    with threadpool_limits(limits=2):
        scores = -cross_val_score(baseline, data.Xdev, data.dev.cnt, cv=splits, scoring=SCORING, n_jobs=1)
        baseline.fit(data.Xdev, data.dev.cnt)
    fitted["Dummy"] = baseline
    results.append({"model": "Dummy", "cv_RMSE": float(scores.mean()), "cv_std": float(scores.std()),
                    "fit_seconds": time.perf_counter() - tick})
    for name, (pipeline, grid) in model_specs(seed=SEED).items():
        print(f"调参 {name} ...", flush=True)
        search = GridSearchCV(pipeline, grid, scoring=SCORING, cv=splits, refit=True,
                              n_jobs=1, return_train_score=True, error_score="raise")
        tick = time.perf_counter()
        with threadpool_limits(limits=2):
            search.fit(data.Xdev, data.dev.cnt)
        elapsed = time.perf_counter() - tick
        fitted[name] = search.best_estimator_
        table = pd.DataFrame(search.cv_results_)
        table["mean_cv_RMSE"] = -table.mean_test_score
        for fold in range(3):
            table[f"fold{fold + 1}_RMSE"] = -table[f"split{fold}_test_score"]
        table.sort_values("rank_test_score").to_csv(out / f"tables/tuning_{name}.csv", index=False)
        best = table.iloc[search.best_index_]
        params = {key.replace("model__estimator__", ""): value for key, value in search.best_params_.items()}
        tuning.append({"model": name, "best_params": params, "best_cv_rmse": float(-search.best_score_),
                       "best_cv_std": float(best.std_test_score), "n_candidates": len(table),
                       "fold_rmse": [float(best[f"fold{i}_RMSE"]) for i in range(1, 4)], "fit_seconds": elapsed})
        results.append({"model": name, "cv_RMSE": float(-search.best_score_),
                        "cv_std": float(best.std_test_score), "fit_seconds": elapsed})
        print(f"{name}: CV RMSE={-search.best_score_:.3f}，参数={params}", flush=True)
    return fitted, tuning, results


def select_model(tuning, out):
    selected = min(tuning, key=lambda row: row["best_cv_rmse"])["model"]
    write_json(out / "model_selection.json", {"selected_model": selected, "tuning": tuning,
               "criterion": "开发集三折平均 RMSE 最小", "test_used_for_selection": False})
    return selected


def evaluate(data, fitted, results, out):
    """方案冻结后统一预测；直观指标只作评价，不参与调参。"""
    predictions = {}
    exported = data.test[["timestamp", "cnt", "hr", "workingday", "weathersit"]].copy()
    for row in results:
        name = row["model"]
        with threadpool_limits(limits=2):
            train_prediction = fitted[name].predict(data.Xdev)
            predictions[name] = fitted[name].predict(data.Xtest)
        row.update({f"train_{key}": value for key, value in regression_metrics(data.dev.cnt, train_prediction).items()})
        row.update({f"test_{key}": value for key, value in regression_metrics(data.test.cnt, predictions[name]).items()})
        exported[f"pred_{name}"] = predictions[name]
    pd.DataFrame(results).to_csv(out / "tables/model_comparison.csv", index=False)
    exported.to_csv(out / "tables/test_predictions.csv", index=False)
    return predictions


def diagnose(data, prediction, out):
    errors = data.test[["timestamp", "hr", "workingday", "weathersit", "cnt"]].copy()
    errors["prediction"], errors["residual"] = prediction, prediction - data.test.cnt
    errors["month"] = errors.timestamp.dt.strftime("%Y-%m")
    diagnostics = {}
    for key in ["month", "hr", "workingday", "weathersit"]:
        rows = [{key: group if key == "month" else int(group), "n": len(part),
                 "true_mean": float(part.cnt.mean()), "pred_mean": float(part.prediction.mean()),
                 "bias": float(part.residual.mean()), **regression_metrics(part.cnt, part.prediction)}
                for group, part in errors.groupby(key)]
        diagnostics[key] = rows
        pd.DataFrame(rows).to_csv(out / f"tables/test_error_by_{key}.csv", index=False)
    return diagnostics


def explain(data, model, splits, out):
    """在开发期最后一折重拟合解释模型，逐列置换三次；不使用测试期。"""
    train, valid = splits[-1]
    model = clone(model)
    with threadpool_limits(limits=2):
        model.fit(data.Xdev.iloc[train], data.dev.cnt.iloc[train])
        importance = permutation_importance(model, data.Xdev.iloc[valid], data.dev.cnt.iloc[valid],
                        scoring=SCORING, n_repeats=3, random_state=SEED, n_jobs=1)
    rows = [{"feature": name, "mean": float(mean), "std": float(std)} for name, mean, std in
            zip(FEATURES, importance.importances_mean, importance.importances_std)]
    pd.DataFrame(rows).sort_values("mean", ascending=False).to_csv(out / "tables/permutation_importance.csv", index=False)
    return rows


def save_summary(data, out, folds, eda, tuning, selected, results, predictions, importance, diagnostics):
    packages = ["numpy", "pandas", "scipy", "matplotlib", "scikit-learn", "joblib", "threadpoolctl"]
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "packages": {name: importlib.metadata.version(name) for name in packages}, "random_seed": SEED}
    split = {name: {"n": len(frame), "start": str(frame.timestamp.min()), "end": str(frame.timestamp.max()),
                   "target_mean": float(frame.cnt.mean()), "target_sum": int(frame.cnt.sum())}
             for name, frame in [("development", data.dev), ("test", data.test)]}
    summary = {"dataset": {key: value for key, value in data.audit.items() if key != "missing_timestamps"},
               "split": split, "features": FEATURES, "cv_folds": folds, "tuning": tuning, "results": results,
               "selected_model": selected, "selection_criterion": "development TimeSeriesSplit mean RMSE",
               "test_used_for_selection": False, "eda": eda, "importance": importance,
               "test_diagnostics": diagnostics, "selected_test_bias": float(np.mean(predictions[selected] - data.test.cnt)),
               "environment": environment}
    write_json(out / "data_audit.json", data.audit)
    write_json(out / "environment.json", environment)
    write_json(out / "summary.json", summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args(argv)
    for directory in [args.output / "tables", args.output / "figures"]:
        directory.mkdir(parents=True, exist_ok=True)
    try:
        if args.data == DEFAULT_DATA and not all((ROOT / "data/raw" / name).exists() for name in ["hour.csv", "day.csv"]):
            from download_data import fetch_archive
            fetch_archive()
        data = prepare_data(args.data, ROOT / "data/processed")
    except (DataValidationError, RuntimeError) as exc:
        parser.exit(2, f"数据准备失败：{exc}\n")
    eda = explore(data, args.output)
    splits, folds = make_folds(data, args.output)
    fitted, tuning, results = fit_candidates(data, splits, args.output)
    selected = select_model(tuning, args.output)
    predictions = evaluate(data, fitted, results, args.output)
    diagnostics = diagnose(data, predictions[selected], args.output)
    importance = explain(data, fitted[selected], splits, args.output)
    draw_results(data.test, results, predictions, selected, importance, args.output / "figures")
    save_summary(data, args.output, folds, eda, tuning, selected, results, predictions, importance, diagnostics)
    print(pd.DataFrame(results).to_string(index=False))
    print(f"分析完成：{args.output}")


if __name__ == "__main__":
    main()
