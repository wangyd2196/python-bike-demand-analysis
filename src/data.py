"""读取真实源数据、记录质量审计并构造不含目标信息的输入。"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


class DataValidationError(ValueError):
    """源文件未满足约定的字段、类型或取值规则。"""


class BikeDataLoader:
    """加载小时数据，校验时间键、计数与日汇总，并保留审计结果。"""

    COLUMNS = [
        "instant", "dteday", "season", "yr", "mnth", "hr", "holiday",
        "weekday", "workingday", "weathersit", "temp", "atemp", "hum",
        "windspeed", "casual", "registered", "cnt",
    ]
    _BOUNDS = {
        "season": (1, 4), "yr": (0, 1), "mnth": (1, 12), "hr": (0, 23),
        "holiday": (0, 1), "weekday": (0, 6), "workingday": (0, 1),
        "weathersit": (1, 4), "temp": (0, 1), "atemp": (0, 1),
        "hum": (0, 1), "windspeed": (0, 1),
    }
    _WEATHER_NUMERIC = {"temp", "atemp", "hum", "windspeed"}

    def __init__(self, path):
        self.path = Path(path)
        self.audit = {}

    @staticmethod
    def _read_table(path):
        try:
            table = pd.read_csv(path)
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise DataValidationError(f"无法读取数据文件 {path}: {exc}") from exc
        if table.empty:
            raise DataValidationError(f"数据文件没有观测记录: {path}")
        return table

    def _prepare_types(self, df):
        missing = sorted(set(self.COLUMNS) - set(df.columns))
        if missing:
            raise DataValidationError(f"缺少必需字段: {missing}")
        numeric = [name for name in self.COLUMNS if name != "dteday"]
        try:
            df[numeric] = df[numeric].apply(pd.to_numeric, errors="raise")
            dates = pd.to_datetime(df["dteday"], format="%Y-%m-%d", errors="raise")
        except (ValueError, TypeError) as exc:
            raise DataValidationError(f"数据类型转换失败: {exc}") from exc

        self.audit = {
            "source_rows": len(df),
            "source_columns": len(df.columns),
            "source_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "missing_cells": int(df.isna().sum().sum()),
            "exact_duplicate_rows": int(df.duplicated().sum()),
        }
        if self.audit["missing_cells"] or dates.isna().any():
            raise DataValidationError("原始观测存在缺失值；请核查来源。")
        if not np.isfinite(df[numeric].to_numpy(dtype=float)).all():
            raise DataValidationError("数值字段含有无穷值。")
        return dates

    def _validate_values(self, df, dates):
        bad = {
            name: int((~df[name].between(lower, upper)).sum())
            for name, (lower, upper) in self._BOUNDS.items()
        }
        bad.update({
            name: int(((df[name] < 0) | (df[name] % 1 != 0)).sum())
            for name in ["casual", "registered", "cnt"]
        })
        self.audit["range_violations"] = bad
        if any(bad.values()):
            raise DataValidationError(f"字段超出预设范围: {bad}")

        integer_columns = [
            name for name in self.COLUMNS
            if name != "dteday" and name not in self._WEATHER_NUMERIC
        ]
        nonintegers = {
            name: int((df[name] % 1 != 0).sum())
            for name in integer_columns
        }
        if any(nonintegers.values()):
            raise DataValidationError(f"类别、标记和计数字段必须为整数: {nonintegers}")

        mismatches = int((df["casual"] + df["registered"] != df["cnt"]).sum())
        self.audit["target_identity_mismatches"] = mismatches
        if mismatches:
            raise DataValidationError("cnt 与 casual + registered 不相等。")
        calendar_bad = int((
            (dates.dt.month != df["mnth"])
            | (dates.dt.year - 2011 != df["yr"])
            | ((dates.dt.dayofweek + 1) % 7 != df["weekday"])
        ).sum())
        self.audit["calendar_mismatches"] = calendar_bad
        if calendar_bad:
            raise DataValidationError("日期与年月或星期编码不一致。")

    def _record_audit(self, df):
        grid = pd.date_range(df.timestamp.min(), df.timestamp.max(), freq="h")
        missing = grid.difference(df.timestamp)
        q1, q3 = df.cnt.quantile([0.25, 0.75])
        upper = q3 + 1.5 * (q3 - q1)
        self.audit.update({
            "start": str(df.timestamp.min()),
            "end": str(df.timestamp.max()),
            "expected_grid_hours": len(grid),
            "unrecorded_hours": len(missing),
            "unrecorded_by_year": {
                str(year): int(count)
                for year, count in pd.Series(missing.year).value_counts().sort_index().items()
            },
            "unrecorded_hours_action": "保留观测；不补零、不插值，不把缺少记录解释为零需求",
            "rows_removed": 0,
            "cells_imputed": 0,
            "iqr_upper_fence": float(upper),
            "above_iqr_fence_rows_retained": int((df.cnt > upper).sum()),
            "target_min": int(df.cnt.min()),
            "target_max": int(df.cnt.max()),
            "weather_counts": {
                str(category): int(count)
                for category, count in df.weathersit.value_counts().sort_index().items()
            },
            "missing_timestamps": [str(timestamp) for timestamp in missing],
        })

    def _check_daily_totals(self, df):
        daily_path = self.path.with_name("day.csv")
        if not daily_path.exists():
            return
        daily = self._read_table(daily_path)
        if not {"dteday", "cnt"}.issubset(daily.columns):
            raise DataValidationError("日汇总表缺少 dteday 或 cnt 字段。")
        try:
            dates = pd.to_datetime(daily["dteday"], format="%Y-%m-%d", errors="raise")
            counts = pd.to_numeric(daily["cnt"], errors="raise")
        except (ValueError, TypeError) as exc:
            raise DataValidationError(f"日汇总表类型转换失败: {exc}") from exc
        if dates.isna().any() or counts.isna().any() or dates.duplicated().any():
            raise DataValidationError("日汇总表含有缺失值或重复日期。")
        if not np.isfinite(counts).all() or ((counts < 0) | (counts % 1 != 0)).any():
            raise DataValidationError("日汇总租赁量必须为有限的非负整数。")
        daily_counts = pd.Series(counts.to_numpy(), index=dates)
        hourly_sums = df.groupby(df.timestamp.dt.normalize())["cnt"].sum()
        if set(daily_counts.index) != set(hourly_sums.index):
            raise DataValidationError("小时表与日汇总表的日期集合不一致。")
        daily_counts = daily_counts.reindex(hourly_sums.index)
        failures = int((hourly_sums != daily_counts).sum())
        self.audit["daily_crosscheck"] = {
            "matched_days": len(hourly_sums),
            "mismatched_days": failures,
        }
        if failures:
            raise DataValidationError("小时表与日汇总表的日总量不一致。")

    def load(self):
        df = self._read_table(self.path)
        dates = self._prepare_types(df)
        self._validate_values(df, dates)
        df["timestamp"] = dates + pd.to_timedelta(df["hr"], unit="h")
        self.audit["duplicate_timestamps"] = int(df["timestamp"].duplicated().sum())
        if self.audit["duplicate_timestamps"]:
            raise DataValidationError("小时主键重复，必须先核查原始数据。")
        df = df.sort_values("timestamp").reset_index(drop=True)
        self._record_audit(df)
        self._check_daily_totals(df)
        return df


CATEGORICAL = [
    "season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit",
    "hour_workingday",
]
NUMERIC = ["temp", "atemp", "hum", "windspeed", "time_idx"]
FEATURES = CATEGORICAL + NUMERIC


def make_features(df):
    """使用日历和当小时天气；目标及其人群分项不进入输入。"""
    features = df.copy()
    features["hour_workingday"] = (
        features["hr"].astype(str) + "_" + features["workingday"].astype(str)
    )
    features["time_idx"] = (
        features.timestamp - pd.Timestamp("2011-01-01")
    ).dt.total_seconds() / 86400
    return features[FEATURES].copy()
