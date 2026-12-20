# 上证综指 HAR 与随机森林次日滚动预测

**正式测试期为 2016-04-21 至 2019-12-31，共 900 个交易日。** RF-TR3 的 MSE、MAE 和归一化 QLIKE 在八个模型中最低。与 RF 相比，MSE 下降 13.02%。与 HAR-TR3 相比，MSE 下降 1.71%，按 5 阶 HAC 标准误进行的双侧 DM 检验未达到 5% 显著性水平。

- [滚动预测与三项比较报告](report/SSEC_滚动预测与三项比较.pdf) · [900 日逐日预测](results/predictions.csv) · [八个模型的平均损失](results/metrics.csv) · [21 项配对检验](results/comparisons.csv)
- [HAR 基准复现](../HAR/) · [随机森林调参](../RF/) · [本阶段固定参数](config/selected_rf.json) · [核验记录](results/checks.txt)

本目录可独立运行。所有 RF 使用同一组前期选定参数，不用正式测试误差重新选参。主表 metrics.csv 以 MSE 排序。三个研究问题的比较、逐日损失与推断检验分开保存。

## 复算

在 Code/RF_rolling 目录打开终端。测试环境为 Python 3.12.16，建议使用独立虚拟环境。先安装依赖，再根据目的选择命令。

```bash
python -m pip install -r requirements.txt
python workflow/verify.py --refit
python workflow/run.py --scores-only --out replay
python workflow/run.py --workers 4 --out full_run
```

第二行验证已交付数据和结果，独立重训首个、第 450 个和末个窗口的 12 片森林。第三行从已保存的预测重建全部比较表，并进行上述抽查。第四行从原始 CSV 完整重训，按五个交易日保存临时进度，同一输入和代码版本中断后可以继续。每个任务只用一个进程拟合一片森林，程序并行处理不同的预测窗口。两种运行模式默认都保留交付的 results 目录。

## 数据与参数

- data/SSEC_OxfordMan_all.csv 与 [HAR 复现版](https://github.com/muhua670/---/tree/449f69386bb97eee476d4169079613f1d8cf8580743ce4c9e0f296fb4da6b299/Code/HAR) 一致。数据为小组从 VBLab 保存的 Oxford-Man 历史副本导出的日度上证综指序列。源文件的 SHA-256 见 config/har.json。
- data/har_reference.csv 为该版 900 日 HAR 预测表。程序从原始样本重新拟合 HAR，再与此文件核对。原表 TR1、TR2、TR3 分别对应本文 HAR-TR1、HAR-TR2、HAR-TR3。
- config/selected_rf.json 直接取自前次调参结果。2014-04-04 至 2016-04-20 共 500 个验证日，以平均 MSE 为准。固定 128 棵树、每次分裂 2 个候选特征、最小叶节点样本数 10、不限深度、有放回抽样、平方误差分裂、随机种子 42。验证阶段的其他种子和树数未用于本次正式测试。
- 原论文为 Wen et al. (2022)，[DOI 10.1002/for.2807](https://doi.org/10.1002/for.2807)。四个随机森林为本项目机器学习扩展。

## 预测方法

src/rolling.py 保留 Var1 前十位交易日期。筛选 2005-01-04 至 2019-12-31 的 3643 个交易日，RV = rv5 × 10000，不开平方、不年化。取最近 2743 个已知交易日，获得 2722 行日值、近 5 日和近 22 日均值，均包含发出日。每次独立拟合后窗口向前移动一个交易日，不继承上一日的树。

先构造原始特征，再按日、周、月分列求同一窗口上限。TR1 为 P95，TR2 为均值加两倍样本标准差，TR3 为 P75 + 1.5 × (P75 − P25)。分位数采用 Hazen 插值。上限覆盖全部 2722 行，包括已知的预测输入。训练特征取前 2721 行，配对标签取后 2721 行的日列，截尾组的训练标签同步截尾。最后一行用于预测。实际值一律是下一交易日未经截尾的 RV，评分后才能进入下一次训练。首个发出日 2016-04-20，目标日 2016-04-21，末个目标日 2019-12-31。

## 评价口径

src/compare.py 按目标日配对。RQ1 用原始 HAR 对比原始 RF。RQ2 用原始 RF 对比三种 RF-TR。RQ3 将三种 HAR-TR 与同规则的 RF-TR 分别比较。主指标为 MSE，同时保留 MAE 和 QLIKE，每项均越低越好。令 r = 实际值 / 预测值，归一化 QLIKE = r − log(r) − 1。另存论文式（8）的 log(预测值) + r，二者的同日模型损失差相同。百分比降幅使用归一化形式。

以基准逐日损失减候选逐日损失为 d，gain_pct = 100 × mean(d) / 基准平均损失。正数表示候选误差较低。wins 按严格正差统计，ties 为相等天数。DM_simple = √900 × mean(d) / sd(d)，用于和前次 HAR 复现的样本标准差口径衔接。DM_HAC5 对应采用 Bartlett 权重、5 阶滞后的长期方差估计，自协方差分母为 900，同时给出 1、10、22 阶敏感性结果。p 值为双侧标准正态近似。p_HAC5_Holm7 在每项损失的 7 组比较内校正，p_HAC5_Holm21 对全部 21 项一起校正。检验为初步统计比较，不代表因果识别。

高波动组按 900 日实际 RV 从高到低取 90 日，仅用于预测后的误差归因，不用于训练、截尾阈值或调参。测试前原始 RV 第 95 百分位超过测试期最大值，不能据该门槛分出非空高波动组。各年与高低组是两套不同的切分，不能重复加总。

## results 文件

| 文件 | 内容 |
|---|---|
| predictions.csv | 900 行并列发出日、目标日、真实值和 8 个预测 |
| first_window.csv、windows.csv | 首窗与全部 3600 个规则窗口的日期、上限、输入、标签、截尾数量、两类预测和树间标准差 |
| trees.npz | NumPy 压缩包。按 RF、RF-TR1、RF-TR2、RF-TR3 四个键读取 900 × 128 的逐树预测，日期顺序与 predictions.csv 一致 |
| daily_losses.csv | 7200 条误差、平方误差、绝对误差、两种 QLIKE 及事后分组。error 定义为实际减预测 |
| metrics.csv、metrics_periods.csv | 总体及按年份、按波动分组的损失。bias_forecast_minus_actual 是预测减实际的均值 |
| comparisons.csv | 7 组配对 × 3 项损失。含检验、相对降幅、胜出天数和剔除最大绝对损失差当日的诊断 |
| paired_daily.csv、paired_periods.csv | 同日损失差、累积差以及分段差。contribution_full_mean 为各段损失差之和除以 900 |
| truncation_audit.csv、regimes.json | 预测输入与训练标签被截尾的频数、分组阈值 |
| environment.json、checks.txt | 实际运行版本、HAR 存档核对误差和独立验证日志 |

windows.csv 中 raw_D/W/M 为未截尾输入，live_D/W/M 为送入模型的输入。capped_D/W/M 只统计训练特征，capped_labels 统计训练目标，均以 2721 为分母。raw 表示对应的原始 HAR 和 RF 无截尾，cap 留空。保存的是每棵树的预测值，不含已训练树对象。

## 文件核对与报告排版

在当前目录运行 `sha256sum -c MANIFEST.sha256` 可核对提交文件的内容。两阶段的 `selected_rf.json` 应逐字节相同。逐树文件保存预测数值，不包含训练后的模型对象。

如需重新排版本次报告，另装 PyMuPDF、fonttools 和 Noto Serif CJK、Noto Sans CJK 的 Regular 与 Bold 字体集合，运行 `python report/render.py results memo.pdf`。字体目录默认设为 `/usr/share/fonts/opentype/noto`，也可用环境变量 `NOTO_DIR` 指定。报告的表图从结果文件读取，文字解读对应本次固定样本和配置。重算模型和结果表无需安装排版依赖。
