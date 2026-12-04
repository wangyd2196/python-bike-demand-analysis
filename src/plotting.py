"""根据真实观测、模型预测和置换结果绘制八张报告图表。"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt


def configure():
    font_path = Path("C:/Windows/Fonts/simhei.ttf")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=font_path,
        ).get_name()
    else:
        plt.rcParams["font.sans-serif"] = [
            "Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans",
        ]
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.labelcolor": "#303d4b",
    })


def save(fig, directory, name):
    fig.tight_layout()
    fig.savefig(Path(directory) / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_eda(dev, directory):
    """只对开发期绘制月度、小时、天气分组及相关性图。"""
    configure()
    monthly = dev.set_index("timestamp").resample("MS").cnt.agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(9.2, 3.7))
    ax.plot(monthly.index, monthly["mean"], "o-", color="#236c8b", linewidth=2)
    ax.set(
        title="开发集月均小时需求", xlabel="月份",
        ylabel="平均租赁次数 / 小时",
    )
    ax.grid(axis="y", alpha=0.2)
    save(fig, directory, "fig01_monthly.png")

    hourly = dev.groupby(["hr", "workingday"]).cnt.mean().unstack()
    fig, ax = plt.subplots(figsize=(9.2, 3.7))
    for key, label, color in [
        (1, "工作日", "#236c8b"), (0, "非工作日", "#c77b28"),
    ]:
        ax.plot(
            hourly.index, hourly[key], "o-", label=label,
            color=color, markersize=4,
        )
    ax.set(
        title="工作日与非工作日的小时需求", xlabel="小时",
        ylabel="平均租赁次数 / 小时", xticks=range(0, 24, 2),
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    save(fig, directory, "fig02_hour_workday.png")

    fig, ax = plt.subplots(figsize=(9.2, 3.7))
    categories = sorted(dev.weathersit.unique())
    groups = [dev.loc[dev.weathersit == category, "cnt"] for category in categories]
    ax.boxplot(
        groups,
        tick_labels=[
            f"天气编码 {category}\nn={len(values):,}"
            for category, values in zip(categories, groups)
        ],
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#c8dfe6", "edgecolor": "#236c8b"},
        medianprops={"color": "#c77b28"},
    )
    ax.set(title="天气类别与需求分布", ylabel="租赁次数 / 小时")
    ax.text(
        0.99, 0.98, "箱线图隐藏离群标记，原始记录全部保留",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        color="#596976",
    )
    save(fig, directory, "fig03_weather.png")

    columns = ["cnt", "temp", "atemp", "hum", "windspeed", "hr", "time_idx"]
    correlation = dev[columns].corr()
    labels = ["需求", "温度编码", "体感编码", "湿度编码", "风速编码", "小时", "时间趋势"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    image = ax.imshow(correlation, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set(
        xticks=range(len(columns)), yticks=range(len(columns)),
        xticklabels=labels, yticklabels=labels,
        title="开发集数值变量的 Pearson 相关系数",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=10)
    for row in range(len(columns)):
        for column in range(len(columns)):
            value = correlation.iloc[row, column]
            ax.text(
                column, row, f"{value:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(value) > 0.6 else "#263746",
            )
    fig.colorbar(image, ax=ax, fraction=0.04)
    save(fig, directory, "fig04_correlations.png")


def draw_results(test, results, predictions, selected, importance, directory):
    """绘制冻结方案的测试误差、固定窗口曲线、残差和开发期重要性。"""
    configure()
    names = [row["model"] for row in results]
    colors = ["#b5c0c8", "#7ca8ba", "#3f859e", "#c77b28"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax, metric, label in [
        (axes[0], "RMSE", "均方根误差 RMSE"),
        (axes[1], "MAE", "平均绝对误差 MAE"),
    ]:
        values = [row[f"test_{metric}"] for row in results]
        ax.barh(names, values, color=colors)
        for position, value in enumerate(values):
            ax.text(value + 1, position, f"{value:.1f}", va="center", fontsize=10)
        ax.set(
            xlim=(0, max(values) * 1.2), xlabel="租赁次数 / 小时", title=label,
        )
        ax.invert_yaxis()
    save(fig, directory, "fig05_model_comparison.png")

    prediction = np.asarray(predictions[selected])
    chart = test[["timestamp", "cnt"]].copy()
    chart["prediction"] = prediction
    chart = chart[chart.timestamp < chart.timestamp.min() + pd.Timedelta(days=14)]
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    ax.plot(
        chart.timestamp, chart.cnt, label="真实需求",
        color="#263746", linewidth=1.1,
    )
    ax.plot(
        chart.timestamp, chart.prediction, label=f"{selected} 预测",
        color="#c77b28", linewidth=1.0, alpha=0.9,
    )
    ax.set(
        title="独立测试期首十四天的小时需求", xlabel="日期",
        ylabel="租赁次数 / 小时",
    )
    ax.legend(frameon=False, ncols=2, loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    save(fig, directory, "fig06_test_timeseries.png")

    residual = prediction - test.cnt.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    axes[0].scatter(
        prediction, residual, s=6, alpha=0.16, color="#236c8b", rasterized=True,
    )
    axes[0].axhline(0, color="#c77b28", linewidth=1)
    axes[0].set(
        xlabel="预测需求 / 次每小时", ylabel="预测值减真实值 / 次每小时",
        title="独立测试集残差",
    )
    hourly_error = pd.DataFrame({
        "hr": test.hr, "ae": np.abs(residual),
    }).groupby("hr").ae.mean()
    axes[1].bar(hourly_error.index, hourly_error.values, color="#3f859e")
    axes[1].set(
        xlabel="小时", ylabel="平均绝对误差 / 次每小时",
        title="按小时分组的测试误差", xticks=range(0, 24, 4),
    )
    save(fig, directory, "fig07_diagnostics.png")

    labels = {
        "hour_workingday": "小时与工作日交互", "time_idx": "时间趋势",
        "hr": "小时", "temp": "温度编码", "atemp": "体感温度编码",
        "hum": "湿度编码", "windspeed": "风速编码", "mnth": "月份",
        "season": "季节编码", "weekday": "星期", "holiday": "节假日",
        "workingday": "工作日", "weathersit": "天气类别",
    }
    table = pd.DataFrame(importance).sort_values("mean")
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.barh(
        [labels[name] for name in table.feature], table["mean"],
        xerr=table["std"], color="#3f859e", capsize=2,
    )
    ax.axvline(0, color="#596976", linewidth=0.8)
    ax.set(
        title="开发集最后一个验证折的置换重要性",
        xlabel="打乱单个特征后 RMSE 的增加 / 次每小时",
    )
    save(fig, directory, "fig08_importance.png")
