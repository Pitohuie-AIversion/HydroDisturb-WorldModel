# 圆柱升阻力与雷诺数采样图核查

2026-12-05 核查。归档保存了用户提交的 2026-11-16 版本。图适合说明采样工况和文献中的升阻力趋势。引用某个工况的 CFD 力系数时，需另列该工况的力探针、归一化参数和统计时窗。[归档原图](pipeline_calibrated_star_v1.1.html)

## 无量纲定义和原始文献

- 数据集采用圆柱直径 $D=0.30$ m、展向积分长度 $L=3.0$ m、运动黏度 $\nu=1.1889\times10^{-6}$ m²/s。按 $Re=U_0D/\nu$，C04 的 $U_0=0.5$ m/s 对应 $Re=126167.045$，与图上取整的 126,167 一致。[数据集常数](/root/autodl-tmp/datasets/world_model/multi_re_tier1_certification_summary.md:5)
- 取 $q=\tfrac12\rho U_0^2$。平均阻力系数为流向阻力均值除以 $qDL$。整段脉动升力系数为横流总升力除以 $qDL$ 后，在指定时间窗内去均值求 RMS。原图公式的 $F_y$ 采用规范化的横流轴，本项目原始 COMSOL 探针对应 $F_z$，展向是 COMSOL 的 $y$。读取原探针时应按物理方向映射，力系数的参考面积取圆柱迎流投影面积。[上游坐标映射与力系数实现](/root/autodl-tmp/model/g6_dataset_intake/sources/upstream/scripts/calibrate_c04_3d.py:11) · [去均值统计实现](/root/autodl-tmp/model/g6_dataset_intake/sources/upstream/scripts/tier1_tier2_acceptance_pipeline.py:459)
- Schewe 等（2021）图 2 给出平均阻力，图 6 顶栏给出脉动升力。两图的黑实心点是 Schewe（1983）单圆柱参考数据，原实验的 $L/D=10$。切到 Norberg 时，七个截面升力值与其表 3 相符，覆盖 $Re=5{,}000$ 至 $214{,}000$，由压力测量推算。对照 CFD 时要区分单截面和整段积分两种升力，也要注明阻塞和统计窗。页面的 $Re=200{,}000$ 是采样计划阶段分界。[Schewe 图 2](https://elib.dlr.de/143359/1/Schewe2021_Article_InvestigationOfTheSteadyAndUns.pdf#page=5) · [Schewe 图 6](https://elib.dlr.de/143359/1/Schewe2021_Article_InvestigationOfTheSteadyAndUns.pdf#page=8) · [Schewe 原实验](https://doi.org/10.1017/S0022112083001913) · [Norberg 表 3](https://www.electronicsandbooks.com/edt/manual/Magazine/J/Journal%20of%20Fluids%20and%20Structures/2003%20Volume%2017/1/57-96.pdf#page=15)

## 高雷诺数段有两个读图点需要复读

从内嵌像素坐标重新计算的 73 个数值（36 个阻力、37 个升力）与 JSON 一致，68 个绘图控制点也复现了相同的高 Re 分箱与中位数。将坐标叠回论文图 2，下面两点偏离黑实心标记，超过图内声明的约 ±3 像素选点范围。复读位置按附件定义的 1084 × 1440 像素画布表示。[原图坐标和分箱](pipeline_calibrated_star_v1.1.html#calibrated-data) · [论文图 2](https://elib.dlr.de/143359/1/Schewe2021_Article_InvestigationOfTheSteadyAndUns.pdf#page=5)

| 内嵌读点 | 归档值 | 回看论文图 2 |
|---|---|---|
| S1983_CD_31 | (788, 369)，$Re≈1.77×10^6$，$C_D≈0.265$ | 标记落在散点之间。邻近黑点约为 (787, 363) 和 (795, 368)，对应不同 Re 和阻力，原点归属有歧义。 |
| S1983_CD_33 | (800, 359)，$Re≈2.04×10^6$，$C_D≈0.332$ | 同横坐标附近黑点约在 (800, 354)，对应 $C_D≈0.36$。归档读值直接决定 $Re≈1.95×10^6$ 分箱的中位阻力 0.332。 |

## 采样计划和已经落盘的数据

截至核查日，以本机数据目录中的正式完整轨迹文件和 50 帧抽样文件计，23 个计划点有如下覆盖。另列的 C04 有 1,001 帧完整轨迹。Re=10 万仅核对目录登记，继续留作盲测。[数据目录](/root/autodl-tmp/datasets/world_model) · [轨迹提取记录](/root/autodl-tmp/datasets/world_model/extraction_progress.md:9)

| 本机归档 | 个数 | Re（万） |
|---|---:|---|
| 有完整轨迹 | 11 | 4、8、10、18、20、30、35、50、70、100、300 |
| 仅查到 50 帧正式抽样文件 | 2 | 0.5、1.5 |
| 这两类文件均未在该目录查到 | 10 | 1、2、3、6、12、15、25、40、150、200 |

图的星标记录了 11 月 16 日的进度。图中仍列作候选的 Re=20 万、35 万，以及列作运行中或刚启动的 100 万、300 万，现在分别有 676、1,251、1,501、2,001 帧完整轨迹。18 万采用修正后的 `re180k_true`，其来流为 0.71334 m/s。旧 `re180k_mesh1_pilot` 的实际来流是 0.5 m/s，对应 C04 的 Re。图中分组是采样设计，G57 实际使用 Re=30 万、300 万训练，Re=4 万、50 万开发验证。[18 万配置追溯](/root/autodl-tmp/datasets/world_model/multi_re_tier1_certification_summary.md:28) · [G57 实际划分](/root/autodl-tmp/model/g57_curriculum/G57_训练与开发集结果.md:5)

## 用本地 CFD 比较时的两个差异

**文献经验值与 CFD 统计值有实质差距。** 在 C04 的 Re 处，图上默认整段曲线插值得 $\overline C_D≈1.188$、$C'_{L,\mathrm{rms}}≈0.251$。本地 C04 B2 报告为 0.3878 和 0.0239，稳定性标记为 `UNSTABLE`。仅凭两组数值无法区分实验条件、数值模型和取样时窗各自的影响。[C04 B2 原统计](/root/autodl-tmp/datasets/world_model/multi_re_tier1_certification_summary.md:15)

**部分 HDF5 已存力系数与同文件的牛顿力使用了不同的数值尺度。** 只读比较了完整轨迹的 `/aerodynamics/cd, cl` 和 `drag_force_n, lift_force_n`。逐工况用文件的密度、$U_0$、$D$ 及登记的 $L=3$ m 重算 $|F|/(qDL)$，取物理时间后半段、$|F|>10^{-4}$ N 的逐样本幅值比中位数。下表的比值为“已存系数幅值 ÷ 重算幅值”，两个分量的结果在所示精度上一致。[原始字段说明](/root/autodl-tmp/datasets/world_model/world_model_dataset_catalog_v2.md:32) · [按工况取参考量的上游实现](/root/autodl-tmp/model/g6_dataset_intake/sources/upstream/scripts/tier1_tier2_acceptance_pipeline.py:90)

| 工况 | 幅值比 | 工况 | 幅值比 |
|---|---:|---|---:|
| C04 | 1.0000 | Re=8 万 | 0.4021 |
| Re=18 万（修正轨迹） | 2.0354 | Re=20 万 | 1.0000 |
| Re=30 万 | 5.6539 | Re=35 万 | 0.99993 |
| Re=50 万 | 15.7054 | Re=70 万 | 30.7825 |
| Re=100 万 | 1.0000 | Re=300 万 | 565.3933 |

在 Re=8、18、30、50、70、300 万，这些幅值比都与 $(U_0/0.5)^2$ 一致。8 万工况的阻力符号关系与 C04 相反。Re=4 万完整文件缺少该力数据组，10 万盲测文件未打开。这是同文件字段之间的一致性检查。独立确定误差来自哪一步还需要追溯原求解器力探针与导出过程。Re=300 万的 v2 目录列平均阻力 240.6483，按工况参考速度整理的 Tier 1 表列 0.4256；同一工况在图上的文献插值约 0.452。把三者用于报告时，应标清来源。[v2 目录记录](/root/autodl-tmp/datasets/world_model/world_model_dataset_catalog_v2.md:21) · [Tier 1 记录](/root/autodl-tmp/datasets/world_model/multi_re_tier1_certification_summary.md:24)

## 文件和导出核验

原始 HTML 与附件逐字节相同，大小 4,964,747 字节，文件 SHA-256 为 `5097719c09ee4bf2a75251f2b262b4616c2e3c31ca6b6fb574adb1410c2462c8`。内嵌冻结数据段经 LF 换行标准化、去除首尾空白后，其 SHA-256 与页面登记的 `213d721801ec33c7bd2dae11f8b28f157c64159763088ab7a58abac8c4a81afe` 一致。

在离线 Chromium 中实测了整段与截面升力切换、五种采样筛选以及 PNG、SVG、CSV 下载。默认 CSV 含 70 个原始读图锚点。绘图层过滤了 $Re>3×10^6$ 的三个读图点，缩放视窗也无法把它们纳入 CSV。需要全部 73 点时，应读取 HTML 内嵌的 `calibrated-data.graph_reads`。CSV 的计划行保存 Re、来流和规划状态，表中逐工况插值需由控制点单独求取。[原图及数据](pipeline_calibrated_star_v1.1.html)
