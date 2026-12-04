# 共享单车小时需求分析

2026秋《基于Python的问题解析》期末项目。基于真实共享单车运营数据，分析小时、工作日和天气与租赁需求的关系，比较岭回归、随机森林和直方图梯度提升，并以后续时段检验模型表现。

## 数据

使用[UCI Bike Sharing数据集](https://archive.ics.uci.edu/dataset/275/bike%2Bsharing%2Bdataset)（[DOI](https://doi.org/10.24432/C5W894)，CC BY 4.0许可），共17,379条小时记录，覆盖2011—2012年。原始ZIP、CSV及来源记录位于`data/raw/`，处理后的数据位于`data/processed/`。来源、引用与文件哈希见[DATA_SOURCES.txt](DATA_SOURCES.txt)。

## 环境与复现

使用Python 3.12。主要依赖为NumPy 2.5.5、pandas 3.0.1、SciPy 1.18.1、scikit-learn 1.9.1、matplotlib 3.11.2；完整版本见`requirements-lock.txt`。

下载并解压项目，在项目根目录执行：

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_analysis.py
```

macOS或Linux将`.venv\Scripts\python`替换为`.venv/bin/python`。已附原始数据时分析可离线运行；安装依赖需要联网。图表需要系统中文字体，Windows优先使用黑体，其他系统可安装Noto Sans CJK SC。

运行会重新完成数据校验、特征构造、三折时序调参、独立测试和解释分析，生成`outputs/summary.json`、`outputs/tables/`及`outputs/figures/`，并更新处理后的数据。实际运行环境写入`outputs/environment.json`。如需重新核验附带的原始ZIP，可执行`python download_data.py`。

## 代码结构

```text
run_analysis.py       完整分析入口，按步骤调用共享函数
download_data.py      官方数据下载及SHA-256校验
src/data.py           数据类、异常处理与特征构造
src/models.py         预处理、候选模型与统一评价指标
src/plotting.py       探索图与结果图
data/raw/             UCI原始数据及来源记录
data/processed/       清洗数据、模型输入与时间划分
```

开发期为2011年1月至2012年6月，测试期为2012年下半年。13组候选使用相同的三折扩展窗口，以平均验证RMSE选模，固定随机种子42。RMSE、MAE和平均偏差的单位为次/小时；结果同时给出WAPE及固定容差内比例。输入使用当小时实际天气，研究任务为给定天气条件的系统总需求估计。
