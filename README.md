# 共享单车小时需求的时序评估与机器学习分析

项目仓库：https://github.com/wangyd2196/python-bike-demand-analysis

2026秋《基于Python的问题解析》期末项目。使用UCI发布的Capital Bikeshare真实运营聚合数据，分析小时需求的时间与天气特征，比较均值基线、岭回归、随机森林和直方图梯度提升。预测目标为全系统每小时租赁次数，输入包含当小时实际天气和日历信息。

## 阅读与运行入口

- [完整分析Notebook](notebooks/bike_demand_analysis.ipynb)：按数据读取、清洗、探索、调参、评价和解释的顺序展示代码与结果。它调用与命令行相同的`src`模块，可从头执行。
- `python run_analysis.py`：唯一的完整命令行分析入口，从原始数据重建处理数据、结果表和八张图。
- [数据来源与引用](DATA_SOURCES.txt)：官方地址、许可、数据口径和固定哈希。
- [研究报告PDF](report/bike_demand_report.pdf)：13页报告，末页附本仓库链接。分析运行不要求安装Word或PDF生成软件。

在GitHub中点击Notebook可阅读已保存的代码和静态输出；重新计算请使用本地Python环境。

## 数据来源与完整性

数据集为Hadi Fanaee-T于2013年存入[UCI Machine Learning Repository的Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike%2Bsharing%2Bdataset)，DOI为[10.24432/C5W894](https://doi.org/10.24432/C5W894)，采用[CC BY 4.0许可](https://creativecommons.org/licenses/by/4.0/)。租赁日志源于[Capital Bikeshare](https://capitalbikeshare.com/system-data)，发布者添加天气与日历字段；包内Readme列出的天气来源为Freemeteo。

本项目附带的是[UCI原始发布ZIP](https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip)及其原样解压文件。`hour.csv`含2011—2012年的17,379条小时记录、17列，`day.csv`含731天；小时租赁总量为3,292,679次。165个小时没有发布记录，保留缺口，不补零、不插值。全部731天的小时加总均与日文件一致。原始观测不由程序模拟或替代。

ZIP的固定SHA-256：

```text
b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401
```

文件哈希及来源保存在`data/raw/provenance.json`。`download_data.py`先验证ZIP完整性，再读取固定的三个包内文件；完整性校验失败时终止，不替换数据。UCI网页的样本量、温度归一化说明与历史文件存在差异，因此样本量按CSV读取，气象值保留发布的归一化尺度，季节保留原编码。

## 安装环境

使用Python 3.12。在项目根目录打开PowerShell，依次执行：

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python run_analysis.py
```

macOS或Linux将`.venv\Scripts\python`替换为`.venv/bin/python`。`requirements.txt`引用同一份锁定版本清单。

分析包采用已实测版本：

| 包 | 版本 |
|---|---|
| NumPy | 2.5.5 |
| pandas | 3.0.1 |
| SciPy | 1.18.1 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| joblib | 1.6.0 |
| threadpoolctl | 3.8.0 |
| Pillow | 13.0.0 |
| nbformat | 5.11.1 |
| nbclient | 0.11.0 |
| ipykernel | 7.4.0 |

锁文件另含JupyterLab 4.6.7作为浏览器界面，其版本已按官方发行记录核实。实际运行的Python补丁版本、操作系统及分析包版本由程序写入`outputs/environment.json`。锁文件固定主要组件，间接依赖由pip解析安装。

程序固定随机种子42，网格搜索串行执行，底层计算和随机森林最多使用2个线程。已附原始ZIP时数据分析可离线进行；首次安装包以及主动重新下载官方数据需要联网。图表使用系统已有中文字体，Windows优先使用黑体；其他系统可安装Noto Sans CJK SC并确认绘图模块的字体候选设置。

## 在Jupyter中从头运行

完成上述安装后，在项目根目录执行：

```powershell
.venv\Scripts\python -m ipykernel install --sys-prefix --name bike-demand --display-name "Python 3.12 bike demand"
.venv\Scripts\python -m jupyterlab
```

在JupyterLab文件栏打开`notebooks/bike_demand_analysis.ipynb`，选择`Python 3.12 bike demand`内核，使用菜单 **Kernel → Restart Kernel and Run All Cells**。Notebook分步骤调用`src`中的同一套数据校验、模型搜索和绘图函数，重新执行完整研究，不依赖已有汇总表来代替训练。请保留Notebook与项目内`src`、`data`目录的相对位置。

## 命令行参数

默认运行会读取`data/raw/hour.csv`。默认文件缺失时，主入口调用下载模块：先使用附带ZIP；没有ZIP时从UCI官方HTTPS地址下载。单独核验或重新下载数据可执行：

```powershell
python download_data.py
python download_data.py --force
```

主入口接受输入路径和输出目录：

```powershell
python run_analysis.py --data data/raw/hour.csv --output outputs
```

`--data`指定小时CSV；`--output`指定结果目录。处理数据固定写入`data/processed/`。使用自定义CSV时应保持与UCI小时数据相同的字段和语义。

## 模型与时间划分

开发集为2011-01-01至2012-06-30，共13,003条记录；测试集为2012-07-01至2012-12-31，共4,376条记录。探索分析使用开发集，测试集只用于最终评价与误差诊断。

`BikeDataLoader`校验缺失、重复时间、数值范围、日历信息和`casual + registered = cnt`恒等式。输入共13个字段：`season, mnth, hr, holiday, weekday, workingday, weathersit, hour_workingday, temp, atemp, hum, windspeed, time_idx`。`instant`、目标`cnt`及直接组成目标的`casual`、`registered`均不作为输入。

所有模型使用同一套独热编码、连续变量标准化及非负预测规则，预处理放在`Pipeline`内，每一折仅用训练段拟合。完整开发集最终拟合的编码结果为108维，各折宽度由各自训练段决定。

模型参数在`TimeSeriesSplit(n_splits=3, gap=24)`的扩展窗口中搜索。`gap`为24条观测，因原文件缺少部分小时，不等同于严格24个自然小时。每折真实起止时间写入`outputs/tables/cv_folds.csv`。

| 模型 | 搜索参数 | 固定设置 |
|---|---|---|
| 均值基线 | 无 | 开发集目标均值 |
| 岭回归 | `alpha=[0.1,10,100]` | 含小时与工作日交互输入 |
| 随机森林 | `max_depth=[12,None]`、`min_samples_leaf=[2,8]` | 150棵树 |
| 直方图梯度提升 | `learning_rate=[0.04,0.08,0.12]`、`max_leaf_nodes=[15,31]` | `max_iter=250`、`l2_regularization=5`、`early_stopping=False` |

共13组候选、39次交叉验证拟合。先以开发集三折平均RMSE选定模型与参数，再用完整开发集重新拟合，最后评价测试集。测试分数不参与选模。`fit_seconds`记录整个搜索及最终拟合的耗时；交叉验证标准差是折间波动。

## 结果与评价指标

| 模型 | 开发集CV RMSE | 测试RMSE | 测试MAE | 测试R² |
|---|---:|---:|---:|---:|
| 均值基线 | 176.916 | 236.063 | 177.386 | -0.155 |
| 岭回归 | 94.178 | 107.807 | 80.942 | 0.759 |
| 随机森林 | 97.731 | 101.364 | 67.239 | 0.787 |
| 直方图梯度提升 | **82.020** | **82.778** | **58.651** | **0.858** |

选中的梯度提升模型为`learning_rate=0.08, max_leaf_nodes=15`。RMSE与MAE的单位为次/小时；R²为相对测试期均值基准的拟合度，允许为负。

结果表还给出下列直观指标：

- `WAPE_pct`：`100 × sum(abs(预测−真实)) / sum(真实)`，累计绝对误差占实际租赁总量的百分比。
- `within_50_pct`、`within_100_pct`：绝对误差不超过50、100次/小时的样本比例。50和100为统一展示的示例容差，二者不是分类准确率。
- `mean_bias`：`mean(预测−真实)`，负值表示总体低估，单位为次/小时。

完整结果以实际运行生成的表格为准。置换重要性在开发集最后一折验证段计算，展示逐列打乱后RMSE增量及3次重复的标准差；其含义是模型依赖程度，不是因果贡献。

## 文件与输出

```text
README.md                         项目简介与复现说明
requirements*.txt                 分析及Notebook环境主要组件版本
download_data.py                  UCI原始ZIP下载、完整性校验与解压
run_analysis.py                   完整命令行分析入口
src/                              数据校验、模型、评价及绘图函数
notebooks/bike_demand_analysis.ipynb  分步骤完整分析Notebook
data/raw/                         原始发布ZIP、CSV、Readme与来源记录
data/processed/                   清洗数据、特征及时间划分
outputs/data_audit.json            数据审计及缺失时段
outputs/model_selection.json       测试前的选模依据
outputs/summary.json               结果总表与分析摘要
outputs/environment.json           实际运行环境
outputs/tables/                    调参、预测、分组误差、EDA和重要性CSV
outputs/figures/                   八张分析图
report/                           报告文件
DATA_SOURCES.txt                   来源、许可、引用与口径说明
```

`outputs/tables/`包含三折边界、三个模型的完整调参记录、模型对比、逐小时测试预测，以及按月份、小时、工作日和天气分组的误差。重新运行会更新计算输出，不会生成替代原始观测。代码不保存序列化模型文件。

## 结论的适用范围

梯度提升在本次时间留出的后续半年表现最好，仍存在总体低估。同小时实际天气用于输入，因此测试误差对应给定天气条件的需求估计，不能直接作为使用天气预报提前一天预测的误差。样本是系统总量，没有站点库存或借还流向，不能据此直接计算站点调拨方案。原始数据覆盖2011—2012年，结论对应这段运营历史。

## 引用

Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894

Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence, 2*, 113–127. https://doi.org/10.1007/s13748-013-0040-3

