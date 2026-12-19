# 上证综指次日 RV 预测 ｜ HAR 与三种截尾模型

对应 Wen, D., He, M., Zhang, Y. & Wang, Y. (2022), [Forecasting realized volatility of Chinese stock market: A simple but efficient truncated approach](https://doi.org/10.1002/for.2807), Journal of Forecasting 41(2), 230–251。复现期刊第 232–236 页式（1）至（11）、表 1、表 2 和表 3 的一天期结果。以现成日度 rv5 为输入，不含日内收益重建、多步预测、资产配置、其他稳健性实验或随机森林。

## 如何从零复算

在本文件所在的 Code/HAR 目录运行下面三条命令。测试环境为 Python 3.12.16。无须联网取数，安装依赖时可能需要网络。Windows 上可使用 py -3.12 代替 python。

```bash
python -m pip install -r requirements.txt
python src/replicate.py
python workflow/verify.py
```

主程序默认将结果写入 rerun/，保留交付的 results/。可用 --out 选择其他新目录。verify.py 在临时目录独立复跑全部 CSV，再用累加和、手工 Hazen 插值、QR 分解核查 3600 个预测，检查窗口起止、日期和系数回代。验收容差为预测绝对差 1e-9。程序确定性运行，无随机抽样或可训练超参数。

在 MATLAB Online 中保留本目录的相对结构，打开 src/run_har.m 点击 Run。该辅助实现生成四组逐日预测、九项阈值序列、汇总损失、DM 和样本内 R²，写入 matlab_output/。末尾会与 results/ 中的 Python 预测和 DM 比较。MATLAB 版未在 MATLAB 环境实测，表 1 和逐日详细记录以 Python 版为准。

## 输入与来源

- data/raw/SSEC_OxfordMan_all.csv 是小组经 MATLAB Online 导出的原始文件。按项目原记录，来自 [VBLab 中的 Oxford-Man 历史副本](https://github.com/VBayesLab/VBLab/blob/main/Data/RealizedLibrary.mat)。原论文注明 [Oxford-Man Realized Library](https://realized.oxford-man.ox.ac.uk/)。来源链接按历史记录保留，无需依赖网页可用性。数据版本未与作者原文件逐字节校验，副本公开再分发条件待核实。
- config/settings.json 记录 CSV 的 SHA-256、样本、尺度和窗口。对照数字由论文表 1–3 录入 config/paper_table1.csv 与 config/paper_h1.csv，不进入拟合。脚本针对给定数据和 h=1 设有行数、时间及口径检查。
- rv5 中的 5 指分钟采样间隔。rv5 × 10000 是百分数收益率的已实现方差，不开方、不年化。保留 Var1 的前十位日期，不先转 UTC。样本内 rv5_ss 恰与 rv5 逐行相同。

## 计算流程

1. 2005-01-04 至 2019-12-31 共 3643 日。每行以收盘日为发出日，将包含当日的 1、5、22 日原始 RV 均值作为 D、W、M。得到 3622 行，末行没有下一期标签，故全期有 3621 对。
2. 在每个测试发出日收盘后取最近 2743 日，得到 2722 行完整特征。各列分别按 P95、均值加两倍样本标准差、P75 加 1.5 倍四分位距算上限，分位数采用 Hazen。未截尾的 HAR 保留全部原值。
3. 对每个模型，前 2721 行作 X，后 2721 行的日列作 y。含截距 OLS，最后一行输入预测下一日。已知的训练标签按日度上限处理，评分值始终为原始 RV。每个交易日重新估计。阈值可用已知的发出日输入，不含待预测值。
4. 将 900 个目标日按日期对齐。误差为真值减预测，汇总 SE、AE 与两种 QLIKE。各模型相对 HAR 的降幅均用 100 × (1 − 模型平均损失 / HAR 平均损失)。归一化 QLIKE 的百分比不可移用于论文式（8）。
5. 表 3 采用基准损失减候选损失，DM = 差值均值 × √900 / 差值样本标准差。双侧正态近似，未作 HAC 校正。全样本阈值只用于表 1、2 及顺序对照，不传入预测函数。窗口细节由对表推断，未经作者源码确认。

## 结果索引

| results/ 内文件 | 读法 |
|---|---|
| sample.csv | 3643 行原始交易日、rv5、缩放后 RV |
| features.csv | 3622 行原始特征。末行无标签，pretest 表示正式测试前，test 为 900 个目标日 |
| first_window.csv | 首次发出日 2016-04-20，首个目标日 2016-04-21，四行完整演算 |
| predictions.csv | 900 行按目标日对齐，含发出日、实际值、四模型预测。后续模型比较的基准 |
| daily_detail.csv | 3600 行，按日期和模型展开，可复核阈值、输入、系数、预测与损失 |
| metrics.csv | 每个模型的总体平均损失及相对 HAR 的降幅。TR1 至 TR3 表示对应的截尾 HAR |
| table1_stats.csv | 12 行日、周、月描述统计。sd 用 n−1，偏度与非超额峰度用总体中心矩。JB 为 Jarque–Bera，Q5 为五阶 Ljung–Box |
| table2_h1.csv | 全样本回归系数、R²、相对 HAR 的百分点差、先截尾日序列的对照 |
| table3_h1_DM.csv | 九项检验、损失差、近似 p 值、论文值与差异 |
| paper_comparison.csv | 逐项对表。delta 为复算减论文，match_3dp 按论文三位小数精度判断 |
| audit.json | 数据指纹、样本、日期偏移计数、运行版本、核对摘要 |

### 逐日明细字段

- history_start 为原始窗口首日。first_X 与 last_X_train 是参与估计的首末特征日。first_label 与 last_label_date 是相应标签日期。origin_date 是发出日，target_date 是下一交易日。
- raw_D/W/M 是发出日原始特征。cap_D/W/M 是分列上限，HAR 留空。live_D/W/M 是实际输入，last_label 为最后已知训练标签。b0、bD、bW、bM 为截距与三列系数。
- forecast = b0 + bD × live_D + bW × live_W + bM × live_M。actual 为未截尾实际值，error = actual − forecast，SE 和 AE 是误差平方及绝对值。令 r = actual / forecast，QLIKE = r − log(r) − 1，QLIKE_eq8 = log(forecast) + r。
