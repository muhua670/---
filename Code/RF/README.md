# 上证综指原始随机森林调参

**验证期为 2014-04-04 至 2016-04-20，共 500 个交易日。** 按验证期 MSE 选定每次分裂 2 个候选特征、叶节点最少 10 个样本、128 棵树和随机种子 42。四个随机森林版本在正式预测时共用这组参数。

- [调参报告](report/SSEC_RF_调参报告.pdf) · [候选特征数交互对照](report/SSEC_RF_候选特征数对比.html)（下载后用浏览器打开）
- [参数网格](config/grid.json) · [主实验排名](results/primary_ranking.csv) · [入选参数](results/selected_rf.json) · [逐日验证预测](results/primary_predictions.csv)
- [核验记录](results/checks.txt) · [此前的 HAR 复现](../HAR/) · [下一阶段的八模型滚动预测](../RF_rolling/)

## 预先确定的选择规则

使用原始 RV 的日、周、月特征，不截尾。只在 max_features 为整数 1、2 和 min_samples_leaf 为 10、20、50 的六组 RF 中，以 128 棵树、随机种子 42、全部 500 日验证 MSE 最小为准。三组 max_features=3 使用相同数据、同一随机森林实现和 bootstrap，作为全特征 Bagging 对照。两种树数和两个种子的组合用于核查稳定性。分段误差、MAE、QLIKE、Bagging 及额外复查均不参与选参。

所有日期都是交易日期。data/pretest.csv 只含截至 2016-04-20 的日度数据，未携带 2016-04-21 至 2019-12-31 的任何测试观测。实现细节和选择规则在 config/grid.json。最终供后续 RF、RF-TR1、RF-TR2、RF-TR3 共用的候选参数保存在 results/selected_rf.json。本目录只使用测试期前的观测。

## 直接查看

| results 文件 | 内容 |
|---|---|
| primary_ranking.csv | 128 棵、种子 42 的 9 组配置及全期与两个分段的误差。rank_all_9 含 Bagging，rank_within_model 分开排 |
| selected_rf.json | 最终选择的 RF 构造参数及验证指标，直接把 params 字段解包至 RandomForestRegressor 即可 |
| primary_predictions.csv | 500 个目标日，逐行并列 9 组预测、真实值、发出日期和已知训练样本量 |
| stability_winners.csv | 两种树数、两个种子共四个情形，每个情形分别列 RF 和 Bagging 内 MSE 最小者 |
| all_scores.csv | 9 种结构 × 4 个树数与种子情形 × 3 个统计区间，共 108 行 |
| validation_daily.csv | 18,000 个预测记录，含逐日误差、两种 QLIKE、训练截止日期和单树离散度 |
| paired_summary.csv | 同一叶节点、树数、种子下，比较 1→2、1→3、2→3，含分段、胜出天数及单日影响 |
| paired_daily.csv | 每个配对的同日损失差和累计平方误差差值 |
| design.csv | 从 2,743 个交易日构建的 2,721 对特征与次日标签 |
| first_day_nodes.csv、first_day_summary.csv | 首个验证日固定叶节点 10、种子 42，以相同的有放回样本逐树比较 3 种候选特征数 |
| trees.npz | 18 个 500 × 192 的逐树预测数组。用 numpy.load 打开。键如 s42_m2_l10，按目标日升序排列，前 128 列对应 128 树模型 |
| environment.json | 软件版本与训练程序、数据、配置的联合指纹 |

## 如何复现

在本文件所在目录（Code/RF）打开终端。测试环境为 Python 3.12.16，建议使用独立的虚拟环境。启动命令可按本地 Python 名称调整。不需重新下载行情。

```bash
python -m pip install -r requirements.txt
python workflow/verify.py --refit
```

第二行核查交付结果。检查全部 18,000 条预测、三项误差与样本期，在三个代表日分开训练 27 个 128 树模型，逐树核对 192 树的前 128 棵，另用种子 2026 独立检查一个 192 树模型。仅做数值核查可去掉 --refit。

仅用保存的逐树预测重建汇总表并进行小规模抽查，或从原始历史数据重新训练全部森林，分别运行以下两条命令中的一条。

```bash
python workflow/run.py --scores-only --out review_run
python workflow/run.py --workers 4 --out full_run
```

新的结果在指定目录生成。完整训练按每 10 个目标日写入临时检查点。相同输入与程序版本中断后，可用同一个命令继续。并行只分配独立的预测日，每片森林内部 n_jobs=1。只要软件环境一致，改变进程数不会改变模型设定。若要换原始数据或变更网格，需要一并调整日期、维度与验收断言。本项目脚本专用于本次固定实验。

## 口径、核查与解读

- **数据**　历史数据取自小组的 SSEC_OxfordMan_all.csv，与 [HAR 提交版](https://github.com/muhua670/---/tree/449f69386bb97eee476d4169079613f1d8cf8580743ce4c9e0f296fb4da6b299/Code/HAR) 一致。源文件 SHA-256 见配置。只留 Var1 前 10 位交易日期与 rv5 原始十进制文本。使用同一目录层级的 HAR 数据重建该子集，可执行 python src/prepare.py ../HAR/data/raw/SSEC_OxfordMan_all.csv。平常只读预先截取的 data/pretest.csv。data/reference_first128.csv 来自小组前期复核包，仅用于校验。
- **时序**　RV = rv5 × 10,000。输入为发出日及截至当日最近 5、22 日的平均 RV，标签为下一交易日原始 RV。日期、标签、样本划分列不入模。训练期先有 2,221 对已知标签，验证期每天重估一次，最后一天有 2,720 对。A 段为 2014-04-04 至 2015-04-14，B 段为 2015-04-15 至 2016-04-20，各 250 日。B 段承接 A 段已实现的标签。验证全程没有随机打乱日期。树内部的 bootstrap 仅从当时的训练集抽样。
- **模型**　max_features 为整数，决定每个节点随机抽取的候选列数。在分裂需要寻找有效划分时，底层算法可能额外检查特征。整数 1 指每次先看一列，浮点 1.0 则等价于使用全部三列。min_samples_leaf 是每个叶节点所需的最少训练样本数。bootstrap=True，max_samples=None，平方误差分裂，最大深度不限。每日用相同种子从头训练。
- **计算量**　每个种子、每个目标日、每种结构都训练一片 192 棵树的森林。取前 128 棵算术平均得到对应的 128 树预测。主实验合计训练 9,000 片森林、1,728,000 棵树，输出 18,000 条预测。验证程序另做少量独立复算。不同树数之间共享前 128 棵，四种情形的样本相同，不能视作四份独立证据。
- **损失**　error = 实际值 − 预测值，SE 和 AE 为平方与绝对误差。r 为实际值除以预测值，QLIKE = r − log(r) − 1。另存原论文式（8）QLIKE_eq8 = log(预测值) + r。两式在同一日相差 1 + log(实际值)，不改变排序。全部损失越小越好。
- **配对差值**　MSE_gain = 基准 m 的 MSE − 替代 m 的 MSE，正值代表替代方案误差更小。百分比以基准 m 的 MSE 为分母。largest_abs_gap_day 按两方案单日平方误差差的绝对值取最大。gain_excluding_that_day 仅在汇总时移除该日的损失，不修改后续训练集。负值或较小的正值提示排名可能受个别交易日影响。
- **树间离散度**　对同一天的森林，单树平均平方误差减去同日树预测的总体方差，等于平均预测的平方误差。此恒等式只用于描述，不是因果分解。首日节点表记录实际采用的分裂变量，不推断所有候选集合，也不等同于特征重要性。

## 候选特征数的重点对照

- best_by_m.csv 比较每种候选特征数下最优的叶节点大小。compare_m1_m2.csv 控制叶节点大小不变，列出 12 次配对的差值。这两种比较回答不同问题。
- influence_m1_m2_leaf10.csv 按两种 RF 逐日平方误差差值的绝对值排序，显示单日对整体验证期的影响。
- src/inspect_nodes.py 检查首日 384 棵树，src/diagnostics.py 生成重点对照表。src/explore.py 从逐日结果生成交互页面。交互网页位于 report/，复跑生成的网页在新结果目录 compare.html。

## 文件核对与报告排版

在当前目录运行 `sha256sum -c MANIFEST.sha256` 可核对提交文件的内容。两阶段的 `selected_rf.json` 应逐字节相同。逐树文件保存预测数值，不包含训练后的模型对象。

如需重新排版本次报告，另装 PyMuPDF、fonttools 和 Noto Serif CJK、Noto Sans CJK 的 Regular 与 Bold 字体集合，运行 `python report/render.py results memo.pdf`。字体目录默认设为 `/usr/share/fonts/opentype/noto`，也可用环境变量 `NOTO_DIR` 指定。报告的表图从结果文件读取，文字解读对应本次固定样本和配置。重算模型和结果表无需安装排版依赖。
