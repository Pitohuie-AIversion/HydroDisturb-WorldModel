# 从四帧观测预测未来的三维流场

2026-11-24。已用 A830 编码四帧 SI 流场，再用 Clean/Query 预测下一帧潜变量及背景统计量，解码出速度和压力。每一步用自己的输出更新历史窗口。另一个可用的预测器 Mode-FM 从随机源采样，可以给出单成员或集合均值预测。

## 记录结束后的十帧

Re=500,000 的 CFD 记录止于 18.000 s。将第 1198–1201 步的四帧速度和压力连同几何、已知工况交给确定性模型，得到第 **1202–1211 步**的预测，覆盖 **18.015–18.150 s**。每帧含 `[u,v,w,p]` 四个场，网格为 `64×96×192`，预测场中的所有值均有限。这一段超出当前 CFD 记录，精度须由后续实测或求解器输出检验。[四帧输入](/root/autodl-tmp/model/g3_fullflow_v1/forecast/four_frame_history.npz) · [十帧预测](/root/autodl-tmp/model/g3_fullflow_v1/forecast/future_10.npz) · [切片图](/root/autodl-tmp/model/g3_fullflow_v1/forecast/future_10.png)

新推理入口直接消费历史 NPZ。模型启动时校验时序权重绑定的冻结清单，载入对应的编码器与解码器，仅编码输入的四帧。推理不依赖已编码的整条轨迹。在已有真值的 Re=40,000 起点，直接输入四帧重放的十步结果与先前归档中的完整四通道预测逐元素相同。把四帧观测、冻结清单和两份权重单独放入空目录再次运行，Re=500,000 的未来预测档案中全部 20 项数组与首次运行逐元素相同。[运行命令](../README.md#用四帧已知流场预测未来十帧) · [历史输入重放](/root/autodl-tmp/model/g3_fullflow_v1/forecast/history_inference_verification.json) · [独立目录重放](/root/autodl-tmp/model/g3_fullflow_v1/forecast/standalone_replay.json)

## 用留出轨迹检验预测

预先固定第十步为主时距。测试轨迹 Re=80,000 和 700,000 各用四个固定起点，每次只提供四帧历史，再对照之后的 CFD 真值。先在每个起点的有效流体格点计算 RMSE，再平均同一轨迹的起点，最后对两个独立祖先等权。每格依次为速度向量 RMSE（m/s）和压力 RMSE（Pa）。两工况的十步分别为约 0.60 和 0.10 s。[评分协议](/root/autodl-tmp/model/g3_fullflow_v1/study_protocol.json) · [测试前权重锁定](/root/autodl-tmp/model/g3_fullflow_v1/formal_lock.json)

| 预测方法 | Re=80,000 | Re=700,000 | 两轨迹均值 |
|---|---:|---:|---:|
| A830 + 确定性 Clean/Query | 0.02896 / **0.794** | **0.29163 / 99.38** | **0.16029 / 50.09** |
| A830 + Mode-FM，16 成员 SI 均值 | 0.07304 / 3.587 | 0.72075 / 290.97 | 0.39689 / 147.28 |
| A830 潜变量线性外推 | **0.02391** / 1.089 | 0.35508 / 130.77 | 0.18949 / 65.93 |
| 沿用最后一帧真实流场 | 0.03404 / 1.611 | 0.37080 / 124.56 | 0.20242 / 63.09 |
| 最后两帧真实流场线性外推 | 0.02844 / 1.221 | 0.42839 / 138.89 | 0.22842 / 70.06 |

确定性预测在 Re=700,000 上的速度和压力都优于各项对照，在 Re=80,000 上压力最好、速度以潜变量外推最好。当前结果支持在这两个留出工况上评估十步预测，较长时距及其他工况的精度仍须分别验证。[正式评分](/root/autodl-tmp/model/g3_fullflow_v1/test.json) · [独立复算](/root/autodl-tmp/model/g3_fullflow_v1/test_checks.json) · [Re=700,000 真值与预测动画](/root/autodl-tmp/model/g3_fullflow_v1/forecast/example.gif)

## 生成模型与近壁对照

- **Mode-FM。** 按含噪源直线条件流匹配训练六轮，完成 270 次更新。每个成员在各物理步抽取独立源噪声，用四次显式 Euler 更新生成下一状态。锁定 16 个种子，分别解码到 SI 后平均。留出测试的速度能量评分为 **0.24543 m/s**，压力 CRPS 为 **74.13 Pa**；相应预设基线的较优值为 **0.09971 m/s** 与 **29.94 Pa**。四项点预测及概率指标均未达预设门槛。流匹配论文支持这里使用的训练方法，本次的源噪声、积分步数和预测精度来自本地实验。[Flow Matching 原论文](https://arxiv.org/abs/2210.02747) · [训练记录](/root/autodl-tmp/model/g3_fullflow_v1/fm/training_summary.json) · [留出评分](/root/autodl-tmp/model/g3_fullflow_v1/test.json)
- **近壁重构。** 参考 PDEBench 对边界误差单独计分的做法，从相同 A830 权重和完全相同的数据顺序比较两次短程微调，每支 90 次更新。以原 A830 为参照，增加近壁损失后，Re=500,000 的第一层速度误差下降 5.66%，Re=40,000 升高 0.40%。按预设规则保留 A830。[PDEBench 附录](https://proceedings.neurips.cc/paper_files/paper/2022/file/0a9747136d411fb83f0cf81820d44afb-Supplemental-Datasets_and_Benchmarks.pdf) · [近壁选型记录](/root/autodl-tmp/model/g3_fullflow_v1/wall/selection.json)
