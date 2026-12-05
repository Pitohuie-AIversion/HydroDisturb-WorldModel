# HydroDisturb-WorldModel (三维流场时空世界模型)

本项目是服务于 **[HydroDisturb-Bench](https://github.com/Pitohuie-AIversion/HydroDisturb-Bench)** 的三维流场时空世界模型（Spatiotemporal World Model）深度学习架构与表示学习套件，配套交互式可视化前端仓库见 **[HydroDisturb-WorldModel-website](https://github.com/Pitohuie-AIversion/HydroDisturb-WorldModel-website)**。

整体遵循两阶段设计（Two-Stage Architecture，路线 A / FlowWorld-3D V1.3）：
- **Stage 1（三维流场表示学习与潜空间压缩）**：先把 `(u, v, w, p)` 与几何 `(fluid_mask, SDF/D)` 转换为带版本契约的规范化物理张量，再通过 3D DC-AE（Deep Compression Autoencoder，`f8 / C=256`）+ `Spatial Transformer ×1` 压缩为低维连续冻结潜变量 $z_{\text{clean}}$，结合相容流体物理算子（`div_h`、`curl_h`、有效导数掩码）与真实近壁流体层诊断进行独立验收。
- **Stage 2（潜空间时空动力学预测与世界模型）**：在 Stage 1 冻结潜变量与 SHA-256 契约哈希上，构建扰动与物理条件感知的前向时空预测模型（Mode-FM 含噪桥流匹配 / Mode-Res 一步残差 + 纯历史 `b_hat` 头），直接对接 HydroDisturb-Bench 的 C04 高雷诺数圆柱绕流与多雷诺数基准。

当前仓库已固定的核心协议与工程边界：

- HDF5 入库时将速度和压力转为 m/s 和 Pa。NPZ 与 HDF5 共用 SI 场与 SI 统计量 `b`，`batch.spacing` 单位为 m，归一化场的物理头使用 `batch.spacing_over_d(i)`。
- 速度采用联合方差归一化（`ddof=0`，不除以 3），统计量**仅在有效二值流体掩码 `fluid_mask > 0.5` 内等权计算**（不包含网格单元体积空间权重）；前置校验有效流体域 `isfinite`，并在索引外安全清洗固体区 `NaN`，杜绝 `NaN * 0` 污染；
- 固体区域的有限差分使用 valid derivative mask（以及级联二次腐蚀掩码 `valid_div_of_curl_mask`），避免跨固体求导；
- 圆柱近壁评估显式提取第一层真实流体体素 `first_fluid_shell_mask`，拒绝把固体区清零冒充物理无滑移；
- 几何通道 `[fluid_mask, SDF/D]` 通过多尺度注入进入编码器/解码器，解码输出支持固体域硬 mask；
- 导出契约绑定归一化协议、潜变量布局和检查点 SHA-256，供 Stage 2 校验；
- 检查点通过临时文件和 `fsync` 落盘，独占发布后原子更新最佳指针，同时保存 Python/NumPy/Torch RNG、优化器、scheduler 和 AMP scaler（PyTorch 可选）。

## 当前项目进度

| 阶段 | 状态 | 说明 |
| :--- | :--- | :--- |
| **R1 · G0（三维数据契约与物理算子底座）** | **已完成（`f5dc000`）** | 已完成 `src/flow3d/` 核心契约、3 套本地 3D CFD 数据源适配器（含 `c04_wm_25steps_golden.h5` 合成伪数据与 `re180k` 错配自动隔离）、防泄漏切分、逐帧 6 维归一化、相容 `div_h/curl_h`、近壁第一层流体检验、`cli/inspect_data.py` 与 `tests/flow3d/` 4 套单测，并修复 `src/stage1/` 既有 P0 缺陷。 |
| **R2 · G1（Stage 1 结构与双物理头）** | 已完成结构验证 | 3D DC-AE 和两种物理头已通过单卡全尺寸 BF16 前后向测试。重构精度随 R3 训练验收。 |
| **R3 · G2（冻结表示筛选）** | 已完成十步验证 | 在两个独立验证祖先、8 个起点上用相同的轻量预测器筛选，A830 的十步速度和压力 RMSE 均低于 B475。 |
| **R4–R5（条件与时序预测）** | 两种模型均已完成十步预测及留出测试 | 可从四帧原始观测预测未来的三维速度和压力。A830 + Clean/Query 的留出平均点预测通过十步门槛；含噪源 Mode-FM 的 16 成员集合未通过本次点预测与概率评分门槛。 |
| **G43–G52（Stage 1 全轨迹收敛与 Stage 2 配对滚动）** | 已接入仓库管线与契约 | 覆盖短程可微回填（G43）、反馈与分层采样（G44）、速度尺度梯度隔离（G45）、潜场波动与 Euler 方向诊断（G46–G47）、H2 起点监督（G48）、Stage 1 网格谐波与三维能谱（G49）、全轨迹 Stage 1 收敛（G50–G51）与配对全轨迹 Mode-FM（G52，含 `history_clock_cap=2` 与标准 v2 缓存清单）；`re100k` 保持盲测保留。 |

按工况拆开后，十步全场收益集中在 Re=500,000。Re=40,000 的真实流场线性外推误差更低，两条验证轨迹上 H20、H45 的平均误差均以保持最后一帧更低。[分工况验证、近壁误差和独立重放](docs/FlowWorld3D_Validation_Calibration_20261124.md)

训练权重、冻结缓存和物理场预测保存在本地运行目录。下方命令可从一次有数据划分记录的 Stage 1 训练生成这些产物。

## 用四帧已知流场预测未来十帧

本机确定性候选采用 A854 冻结编码器和解码器、G9 时序权重及直接物理场读出。下面的命令从 Re=50 万的最后四帧观测预测之后十帧。可把 `--history` 换成同网格、同格式的新观测。候选包已经保存滚动系数，首步使用完整增量，从第二步起保留 75%。候选锁定与验收规则（`$FLOW3D_ARCHIVE_ROOT/g13_forecast_lock/lock.json`）· 逐工况开发验证（`$FLOW3D_ARCHIVE_ROOT/g13_forecast_lock/summary.md`）。

```bash
archive="${FLOW3D_ARCHIVE_ROOT:-artifacts/model}"
bundle="$archive/g13_forecast_lock/bundle"
g3="$archive/g3_fullflow_v1"
.venv/bin/python -m flow3d.cli.predict_from_history \
  --history "$g3/forecast/four_frame_history.npz" \
  --cache-manifest "$bundle/cache_manifest.json" \
  --model "$bundle/forecaster.pt" --horizon 10 --device cuda:0 \
  --output artifacts/my_future_10.npz
```

输入中的 `fields` 为四帧 SI 速度和压力，`geometry` 为流体掩码与归一化有符号距离。文件同时声明轴序、单位、网格间距、观测时刻和起报时可用的工况。输出 `fields` 的形状为 `[10,4,64,96,192]`，通道顺序为 `u,v,w,p`。每帧附带物理时间。完整输入示例（`$FLOW3D_ARCHIVE_ROOT/g3_fullflow_v1/forecast/four_frame_history.npz`）· G13 十帧预测（`$FLOW3D_ARCHIVE_ROOT/g13_forecast_lock/forecast/re500k_after_record_h10.npz`）。

复现 G3 的生成式模型时，使用 `--model "$g3/fm/forecaster.pt"` 和与它配套的 `--cache-manifest "$archive/g2_tenstep_v1/head_a/cache/cache_manifest.json"`，并加 `--flow-matching`。默认输出 16 个成员解码后 SI 场的均值，加 `--member-seed 9100` 可导出单成员。[历史预测与测试](docs/FlowWorld3D_Future_State_Forecast.md)

确定性 Clean/Query 支持用 `--increment-factor` 覆盖检查点里的系数。学习到的变化率仍乘以无量纲步长，六维统计量由原预测头计算。旧检查点的默认系数为 1，输出 NPZ 中的 `increment_factor` 记录实际取值。训练时可用 `flow3d.cli.forecast run --model clean-query --increment-factor 0.75` 选择同一规则。[架构图 V1.3.4](docs/FlowWorld3D_V1_3_4_技术路线修订版.drawio)

要比较 G14 的物理场混合读出，在上面的确定性预测命令中加入 `--si-model-weight 0.5`。对于第 `h` 个采样间隔，先从最后两帧原始观测计算 `L = x[t] + h * (x[t] - x[t-1])`，再在流体格点输出 `L + w * (F - L)`。参数 `w` 是模型场 `F` 的占比，0 给出两帧外推，1 给出模型场。省略参数时沿用 G13 直接解码。该选项对四个 SI 通道使用同一权重，输出文件记录 `si_model_weight`。如果同时启用首层残差修正，先修正模型场再混合。开发集的五组固定权重可用[混合评估脚本](scripts/evaluate_g13_si_blend.py)重放。分工况结果（`$FLOW3D_ARCHIVE_ROOT/g14_si_blend/summary.md`）。

G14 在 Re=4 万的全部 27 个二十步开发起点上，25% 模型权重的全场速度和压力 RMSE 均低于纯模型及纯外推，首层速度仍以纯外推更准。Re=50 万在十步和二十步的两项全场平均误差均以纯模型最低。当前两个开发 Re 各有一条独立求解轨迹。后续采集优先补同一 Re 的不同初值，先按求解祖先划分数据，再取时间窗。比较跨工况结果时，除原生十步和二十步外，还应同时对齐历史跨度及目标时距（对流时间单位 CTU）。两工况原始历史入口复验（`$FLOW3D_ARCHIVE_ROOT/g14_si_blend/cli_replay/verification.json`）。

另用 Stage 2 原训练轨迹（Re=30 万、300 万）拟合按四帧变化幅度、曲率及目标时距选权重的模型。它在开发集全部 128 个起点与时距组合上都给出纯 G13；Re=4 万的全部 64 个组合均有特征超出训练范围。预测入口仅提供显式固定权重。历史自适应权重实验（`$FLOW3D_ARCHIVE_ROOT/g14_si_blend/history_gate/summary.md`）。

本机 G10 已从同一 G9 时序检查点分别续训两步与四步监督。两个开发工况使用原步长自由滚动 20 步时，四步组的等权平均压力误差为 27.49 Pa，两步组为 28.64 Pa。两步组的全场速度误差为 0.10165 m/s，四步组为 0.10959 m/s。Re=10 万保留给后续盲测。逐工况结果与权重（`$FLOW3D_ARCHIVE_ROOT/g10_mode_res_increment/summary.md`）。

要复现 G11 的近壁读出实验，可在原始 SI 历史预测命令中加入 `--origin-residual shell-velocity`。预测器在每个未来时刻，将起报观测与同帧重构的速度差加到首层流体格点。默认采用恒定权重，`--residual-half-life-s` 可指定物理半衰期（秒）。G11 评估同时记录首层速度误差和首层到相邻流体格点的速度差误差。G11 实测与训练权重（`$FLOW3D_ARCHIVE_ROOT/g11_near_wall_readout/summary.md`）。

G14 近壁配对训练从同一 G10 检查点续训 Stage 2。两组均使用 G11 的首层速度监督，实验组额外拟合相邻两层流体格点的三分量速度差（外层减内层）。每组续训 86 次，使用原批量 2，22 次辅助更新，对照组和实验组接收相同的样本与噪声。两次配对均显示，在 Re=50 万的二十步预测中，第 1→2 层速度差误差降低约 2.2%，第 2→3 层升高约 3.3%。该损失保留为实验选项。[配对训练与评分脚本](scripts/compare_stage2_wall_gradient.py) · 两次训练与分层验证（`$FLOW3D_ARCHIVE_ROOT/g14_wall_gradient/summary.md`）。

新观测文件可用 `numpy.savez_compressed` 写入下表中的数组。各帧沿用同一网格，时间从早到晚排列。

| NPZ 键 | 输入约定 |
| --- | --- |
| `fields`, `axis_order`, `channels`, `units` | FP32 数组 `[4,4,64,96,192]`，轴序字符串 `T,C,Z,Y,X`，通道 `["u","v","w","p"]`，单位 `["m/s","m/s","m/s","Pa"]`。流体格点须有限。 |
| `geometry`, `geometry_channels`, `spacing_zyx_m` | FP32 数组 `[2,64,96,192]`，通道 `["fluid_mask","sdf_over_d"]`。掩码中 1 表示流体，SDF/D 在流体中非负、固体中非正。三个浮点间距按 `dz,dy,dx` 计，单位为米。 |
| `trajectory_id`, `step_indices`, `time_physical_s`, `time_nondim_ctu` | 单个轨迹名、四个等间隔有符号整型求解步、四个以秒计的时刻、四个对流时刻。最后一帧为起报时刻。 |
| `conditions_json` | 标量 JSON 字符串。`known_mask` 和 `valid_mask` 显式标注 `reynolds_number,u0_m_s,diameter_m,viscosity_m2_s,dt_phys_s,dt_ctu,text_prompt,action_schedule` 各项的布尔状态。直径及采样周期须已知。CTU 步长可由物理步长、速度与直径计算。动作如启用，须提供起报时已发布的外源计划、时刻、通道与单位。 |

## 设计与研发文档

### 用真实 CFD 走一遍完整架构

[V1.3.5 架构图](docs/FlowWorld3D_V1_3_5_技术路线修订版.drawio) 第四页给出两条物理监督路径。联合训练将同帧拟能和径向能谱的误差反传给 probe 与编码器；独立读出实验只训练 probe，用于检查冻结 A854 的表征。更换编码器时，程序重新导出配套缓存，训练匹配的时序模型。使用该探针的预测可加 `--latent-probe`；再加 `--latent-only` 即跳过 SI 解码，输出预测的六维统计量、无量纲拟能与 16 档对数能谱。集合输出逐成员保留这些指标。

执行依据是用户确认的 [V1.3.2 两页原图](docs/FlowWorld3D_V1_3_2_技术路线修订版.drawio)。单卡入口按原图的连线核对 V1.3.5，另外列出后者补充的 G13 和 G15 实验。冻结的 Head-B 使用自身编码的潜变量和配套 FM 权重，在 Re=4 万、50 万两条公开开发轨迹上评估重构、独立探针和自由预测。输出中的 `summary.md` 汇总实测，`dataflow.json` 记录每条连线的图纸出处与证据。动作接口用人工计划检查方向、幅值、频率与发布时间，物理响应还需成对 CFD。[运行程序](scripts/run_flow3d_architecture_pipeline.py)

单独复核圆柱侧壁通量时，可直接使用冻结权重和已有预测。下面的命令读取 G16 在 Re=4 万的四帧历史，将后续两个预测及末帧保持预报与各自目标步的 CFD 配对。在最后一个目标步，程序还用同帧潜变量和统计量 `b` 重构物理场，单独检查 Stage 1 的读出。CFD 导出的是格心速度。程序从流体一侧重建壁面法向速度，积分得到有符号净通量和绝对通量（m³/s），并计算与 CFD 的局部法向速度 RMSE（m/s）。法向从固体指向流体，积分范围为采样高度内的圆柱侧壁。结果写入新目录。[冻结预测评分入口](scripts/check_cylinder_wall_flux.py)

```bash
archive="${FLOW3D_ARCHIVE_ROOT:-artifacts/model}"
scores=$(mktemp -d "$archive/wall-score-XXXXXX")
.venv/bin/python scripts/check_cylinder_wall_flux.py \
  --archive-root "$archive" --candidates "$archive/g16_stage1_training_contract/candidates" \
  --output "$scores/verification.json"
```

要定位 Stage 1 的近壁误差，下面的只读诊断对 Re=4 万、50 万两条开发轨迹各重构 50 帧。每帧使用观测的六维统计量，同时把真实归一化 CFD 直接送入同一物理读出，核对单位恢复。报告保留首层流体格心的法向误差、流体侧外推的壁面通量，以及 Curl、标量势梯度、学习均值和同帧速度均值的分项结果。逐项移除时沿用同一组冻结权重。每个工况的 50 个连续时刻来自同一条轨迹。[同帧归因入口](scripts/check_stage1_wall_attribution.py)

```bash
archive="${FLOW3D_ARCHIVE_ROOT:-artifacts/model}"
scores=$(mktemp -d "$archive/stage1-wall-XXXXXX")
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python scripts/check_stage1_wall_attribution.py \
  --archive-root "$archive" --candidates "$archive/g16_stage1_training_contract/candidates" \
  --device cuda:0 --output "$scores/verification.json"
```

完整架构流程包含训练，可在计划重新训练时运行。

```bash
archive="${FLOW3D_ARCHIVE_ROOT:-artifacts/model}"
run_dir=$(mktemp -d "$archive/g15-run-XXXXXX")
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python scripts/run_flow3d_architecture_pipeline.py \
  --archive-root "$archive" --output "$run_dir" \
  --clip-weights "$archive/g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
```

候选 Head-B 的单帧连通性检查通过正式 Stage 1 训练器计算损失。训练检查点保存本次实际使用的精度、全局批量、AdamW 参数、训练帧和随机状态。`candidates/verification.json` 的 `codec.train_metrics` 保存训练损失各分量，`codec.resume_verification` 保存下一步恢复核对结果。若要在同一训练帧上续训一轮并重新生成配套缓存和 FM 权重，使用下列命令，`run_dir` 指向上面的运行目录。

```bash
resume_dir=$(mktemp -d "$archive/head-b-resume-XXXXXX")
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python scripts/check_candidate_flow_pipeline.py \
  --archive-root "$archive" --output "$resume_dir" \
  --resume-codec "$run_dir/candidates/g15_candidate_head_b_epoch_000001_step_000000001.pt" \
  --clip-weights "$archive/g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
```

正式 Stage 1 配置通过 `probe.enabled: true` 启用监督，`probe.loss_weight` 同时加权拟能的 log1p MSE 与 16 档 log10 能谱的 MSE。现有 G13 的 A854 权重继续作为历史基线。候选 FM 可选 `--candidate-conditions`，使用逐帧五个条件 token、对流时钟和条件化的统计量预测头。已缓存文本向量随权重保存；首次编码新文本时，`FLOW3D_CLIP_WEIGHTS` 指向同一 ViT-B/32 文件。重建虚拟环境后，可用 `uv pip install --python .venv/bin/python 'clip @ git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'` 安装本次复验所用的可选文本编码器。

### 按原图比较四种冻结表征

V1.3.2 的表征选择实验比较 GroupNorm／无仿射 RMSNorm 与 Head-A／纯 Curl 的四种组合。四组共享初始骨干、probe、读出卷积核、训练帧顺序与优化器设置。程序先实测共同批量，再依次训练、重新导出各自的潜变量、训练配套条件 FM，在两个公开开发祖先的相同起点对比重构、H10 自由预测和独立 probe。实验目录中的 `protocol.json` 在选模之前登记，`comparison.json` 绑定证据文件，`summary.md` 按工况列出 SI 误差。[同预算实验入口](scripts/run_matched_architecture.py)

```bash
archive="${FLOW3D_ARCHIVE_ROOT:-artifacts/model}"
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python scripts/run_matched_architecture.py \
  --archive-root "$archive" --run-dir "$archive/g17_matched_architecture" \
  --clip-weights "$archive/g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
```

### 同预算比较纯 Curl 与扩展 Head-B

`--comparison head-b` 为两种 Head-B 单独登记对照。两组都使用无仿射 RMSNorm，共享骨干、probe、矢量势和压力的初值。扩展组额外学习标量势梯度和均匀速度分量，这两项初始输出为零。准备阶段在三条 Stage 1 训练轨迹上各取一个登记帧，核对两组的初始读出、两项 probe 监督和扩展分支的梯度。

```bash
archive="${FLOW3D_ARCHIVE_ROOT:-artifacts/model}"
run_dir="$archive/g20_matched_head_pair"
.venv/bin/python scripts/run_matched_architecture.py --comparison head-b \
  --archive-root "$archive" --run-dir "$run_dir" --prepare-only
```

正式运行会实测两组的共同批量。每组训练 60 轮 Stage 1，冻结最后一轮并单独导出缓存，再训练 6 轮条件 FM。两条公开开发轨迹各评估全部 50 帧重构及三个起点的十步预测，同时比较全场速度、压力、第一层流体速度与圆柱壁面法向速度误差。首个起点继续滚动至 H20 和 H45。各组评分同时记录 CFD、预测与末帧保持的净通量和绝对通量。[开发集评分](scripts/evaluate_matched_stage1.py)

```bash
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python scripts/run_matched_architecture.py --comparison head-b \
  --archive-root "$archive" --run-dir "$run_dir" \
  --clip-weights "$archive/g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
```

结果写入 `comparison.json` 和 `summary.md`。使用同一运行目录和 `--verify-existing` 可以只复核已有结果。Re=10 万按原登记留给后续盲测。

### G49–G52 Stage 1 全轨迹收敛与 Stage 2 配对管线

- **G49（Stage 1 速度重构与网格纹理）**：引入可选的二维网格谐波损失 `grid_harmonic_loss`（`loss.grid_harmonic_weight`，默认 `0.0`，见 [field_losses.py](src/flow3d/training/field_losses.py) 与 [G49 配置](configs/flow3d/g49_stage1_velocity.yaml)），配套训练入口 [train_g49_stage1_velocity.py](scripts/train_g49_stage1_velocity.py)、梯度核验 [verify_g49_stage1_velocity.py](scripts/verify_g49_stage1_velocity.py) 及全域动能/拟能/三维径向能谱评估 [score_g49_spatial_energy.py](scripts/score_g49_spatial_energy.py)。
- **G50（全轨迹 Stage 1 训练与硬件优化）**：基于 G49 低学习率基线覆盖 `re200k`（656 帧）、`re350k`（1,231 帧）、`re1m`（1,481 帧）全部合格帧，使用锁页内存预打包批次（[g50_fast_batches.py](scripts/g50_fast_batches.py)）与硬件/`Conv3d` 布局基准（[benchmark_g50_hardware.py](scripts/benchmark_g50_hardware.py)、[benchmark_g50_conv3d_layout.py](scripts/benchmark_g50_conv3d_layout.py)、[train_g50_full_stage1.py](scripts/train_g50_full_stage1.py)、[train_g50_fast_pass.py](scripts/train_g50_fast_pass.py)）。
- **G51（Stage 1 全轨迹收敛监控）**：在 G50 基础上以预设内部验证平台期/学习率规则续训至收敛（[g51_convergence.py](scripts/g51_convergence.py)、[train_g51_stage1_convergence.py](scripts/train_g51_stage1_convergence.py)），并使用 [g51_spatial_monitor.py](scripts/g51_spatial_monitor.py) 与 [verify_g51_convergence.py](scripts/verify_g51_convergence.py) 审计全帧覆盖与同帧物理重构误差。
- **G52（配对全轨迹 Stage 2 缓存、Mode-FM 训练与交叉解码）**：由 [prepare_g52_stage2_cache.py](scripts/prepare_g52_stage2_cache.py) 导出 `re300k`（1,251 步）与 `re3m`（2,001 步）连续全轨迹潜变量缓存（含标准 v2 `cache_manifest.json` 契约清单）；[train_g52_stage2.py](scripts/train_g52_stage2.py) 配置 `history_clock_cap=2` 与 `history_secant=False` 训练条件 Mode-FM，并通过 [monitor_g52_convergence.py](scripts/monitor_g52_convergence.py)、[evaluate_g52_stage2.py](scripts/evaluate_g52_stage2.py)、[score_g52_cross_decode.py](scripts/score_g52_cross_decode.py)、[verify_g52_stage2.py](scripts/verify_g52_stage2.py) 与 [verify_g52_evaluation.py](scripts/verify_g52_evaluation.py) 完成选模、四帧历史预测与交叉解码归因。

### 其他设计文档

- [G41 故障排查与修复方案](docs/Flow3D_G41_故障排查与修复方案_20261202.md) 与 [G42 编解码与时序配对测试](docs/Flow3D_G42_编解码与时序配对测试_20261202.md) 记录 G41 压力头/百步漂移定位与配对续训对照。
- [G43 短程可微回填实验设计](docs/Flow3D_G43_短程可微回填实验设计.md) 记录 Stage 2 的三组梯度对照、配对窗口和百步验收方法。[实验结果](docs/Flow3D_G43_短程可微回填实验结果.md) 给出两步与百步误差、尾流相位和潜场与背景量的端点替换结果。
- [G44 回填与采样对照](docs/Flow3D_G44_Stage2回填与采样对照.md) 比较训练时开关历史增量直通、中途换入真实潜场或背景量，以及按工况和物理时间分层采样后的百步表现。
- [G45 速度尺度梯度对照](docs/Flow3D_G45_速度尺度梯度对照.md) 检验物理场损失对预测速度尺度的直接梯度，记录尺度涨跌、百步压力和速度、尾流相位及逐成员的尺度交换结果。
- [G46 潜场更新与速度波动放大](docs/Flow3D_G46_潜场更新与速度波动放大.md) 追踪第 10 至 45 步的速度场，比较源噪声、Flow Matching 更新和四帧历史回填对波动幅值与空间方向的影响。
- [G47 四次 Euler 求值的方向](docs/Flow3D_G47_Euler四次求值方向对照.md) 对比同一含噪源在自由积分路径与目标直线上的四次网络输出，并在原始训练批次复核第一次回填后的方向变化。
- [G48 H2 起点速度监督](docs/Flow3D_G48_H2起点速度监督.md) 比较同预算训练后 H2 的历史纠偏能力，以及两个开发工况的第 45、100 步速度、压力和尾流相位。
- [G49 Stage 1 速度重构与纹理对照](docs/Flow3D_G49_Stage1速度重构与纹理对照.md) 记录低学习率对照与网格谐波监督在内部验证、同帧重构和全域三维能谱上的配对对比。
- [V1.3.2 架构文献评估](docs/Flow3D_V132_架构文献评估_20261202.md) 梳理与 V1.3.2 路线相关的文献依据及本地证据。
- **[FlowWorld-3D V1.3 工程设计文档](docs/FlowWorld3D_V1_Development_Design.md)**：总体架构、数学/物理隐患修正、张量契约、目录规划与 R1–R5 验收门槛。
- **[R1 / G0 AI Coding 提示词（已完成）](docs/FlowWorld3D_AI_Coding_R1_Prompt.md)**：首轮数据底座、物理算子与 G0 探针任务规范。
- [R2 / G1 结构任务与验收](docs/FlowWorld3D_AI_Coding_R2_Prompt.md)
- [G0 数据报告](docs/g0_inspection_report.json)保留两组 C04 NPZ 的历史探针，并更新多 Re HDF5 的逐帧核验。当前 3 条轨迹可作瞬态预测，Tier-1 稳态通过数与成对干预数均为 0。
- **[云端 Linux 数据配置模板](configs/flow3d/data.cloud.example.yaml)**：云端节点路径示例，明确列出应上传的 3 条核验 `.h5` 轨迹与严禁上传的隔离数据清单。

## 安装与验证

### 使用 uv 运行测试

在仓库根目录运行下列命令。uv 会按 `uv.lock` 同步 Python 3.12 项目环境和全部测试依赖，pytest 会自动发现 `tests/` 下的用例。

```bash
uv run --locked --python 3.12 --extra all python -m pytest -q
```

仅做数据校验和轻量测试时，使用 `uv sync --locked --python 3.12 --extra data --extra dev`。修改 `pyproject.toml` 中的依赖后运行 `uv lock` 更新锁文件，可用 `uv lock --check` 检查两者是否一致。

### 1. 云端 GPU 完整环境（推荐用于 R2+ 开发与训练）

当前 AutoDL 单卡实例的 CPU 配额、GPU 和内存见[机器配置快照（2026-11-24）](docs/机器配置-2026-11-24-Blackwell.md)。

> **云端版本护栏**：请使用 **PyTorch `2.5.1–2.8.0`**（避开 PyTorch `2.9.0/2.9.1+cu128/cu129` 的 `Conv3d` BF16 cuDNN 显存与性能回归 `pytorch#166643/#166790/#168167`）与 **`h5py>=3.14`**（兼容 `numpy>=2.0` 且修复 Linux `fork` 死锁）。若云端镜像已预装匹配驱动的 CUDA PyTorch，建议用 `--no-deps` 安装本包以免覆盖预装 `torch`：

```bash
# 若云端镜像已预装 CUDA PyTorch (2.5.1 ~ 2.8.x)：
python -m pip install --no-deps -e .
python -m pip install "h5py>=3.14" "pyyaml>=6.0" "pytest>=8" matplotlib tensorboard

# 若为全新虚拟环境：
python -m pip install -e ".[all]"

python -m pytest tests -q
```

其中 `.[all]` 包含 PyTorch、HDF5、YAML、pytest、Matplotlib 和 TensorBoard。也可按需单独安装 `.[torch]`、`.[data]`、`.[dev]` 或 `.[tensorboard]`。

### 后续训练复用 Blackwell 模板

在本机新开 Stage 1 Head-A 实验时，可直接使用[完整训练模板](configs/flow3d/stage1.blackwell.yaml)。在 64×96×192 网格、三条轨迹预载入内存的测试中，单卡 BF16、全局批量 24、16 个 CPU 线程、0 个加载子进程达到 20.49 帧/秒，峰值显存 83.6 GiB。批量 15 的实测吞吐为 20.18 帧/秒，峰值显存 52.7 GiB。

在仓库根目录执行，`DATASET_DIR` 指向本次经核验的 HDF5 数据目录，`RUN_DIR` 指向本次实验独立的输出目录。

```bash
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python scripts/train_stage1_flow3d.py \
  --config configs/flow3d/stage1.blackwell.yaml \
  --dataset-dir "${DATASET_DIR:?请指定本次数据目录}" --save-dir "${RUN_DIR:?请指定本次输出目录}"
```

如果新任务已有模型与训练配置，将上面的 `--config` 一行换为 `--config "$TASK_CONFIG" --runtime-profile configs/flow3d/stage1.blackwell.yaml`。这样可以保留任务自己的模型、损失和学习率。续训时按检查点指定全局批量，例如原五卡实验使用 `--batch-size 5`。其他模型、网格或硬件上的吞吐需用对应任务实测。

在本项目数据集及其镜像上，Stage 1 默认读取 Re=20 万、35 万、100 万三条登记轨迹，按同轨时间段划分训练和内部验证。若只用其中一部分，可通过 `--eligible-files` 指定对应文件。入口在加载流场前核对求解祖先和文件 SHA-256；Re=4 万、50 万用于独立开发验证，Re=10 万保留盲测。[Stage 1 数据登记](src/flow3d/data/stage1_sources.json)

网格按 `(dz, dy, dx)` 填写。`grid.spacing_zyx_m` 是米制间距，`grid.spacing_zyx` 是除以圆柱直径后的无量纲间距。只填米制间距时，模型按 `grid.cylinder_diameter_m` 换算；两者都填时会校验一致性。Curl 和潜空间 probe 使用无量纲间距，SI 散度诊断使用米制间距。同一批次的样本必须在两套单位下各轴间距都一致。

### 用 TensorBoard 查看 Stage 1 训练

默认 Stage 1 配置启用 TensorBoard。在仓库根目录运行训练，在另一个终端打开面板。

```bash
uv run --locked --extra all python scripts/train_stage1_flow3d.py --save-dir checkpoints/stage1
uv run --locked --extra all tensorboard --logdir checkpoints --port 6006
```

浏览器打开 `http://localhost:6006`。`step/` 曲线按成功的优化器更新记录损失、梯度范数和学习率。`train/` 和 `validation/` 曲线按 epoch 显示，验证指标包括速度 RMSE（m/s）、压力 RMSE（Pa）、散度和近壁误差。

每次启动会在 `<save-dir>/tensorboard/` 下建立独立运行目录，完整路径也会写入 `training_summary.json`。从检查点续训时，新目录会先写入检查点保留的 epoch 历史，逐步指标从恢复后的下一次更新开始。可用 `--tensorboard-dir PATH` 指定父目录，或用 `--no-tensorboard` 关闭记录。

### 从已有 Stage 1 权重跑到多步流场预测

使用一次已完成训练的 Stage 1 目录，该目录应含最佳权重指针及记录了数据划分的 `training_summary.json`。`--dataset-dir` 指向这次训练使用的 HDF5 数据与清单。在仓库根目录执行，可将 `--device cuda:0` 改成 `--device cpu`。

```bash
uv run --locked --extra all python -m flow3d.cli.forecast run \
  --checkpoint-dir checkpoints/stage1 --dataset-dir /data/world_model \
  --out-dir artifacts/flow3d_demo --device cuda:0
```

默认使用 4 帧历史、2 步预测，训练 Stage 2 一轮。它只从训练段取窗口，滚动时使用自己的上一步预测，并沿用最后一帧观测的背景统计量 `b`。评估会在同一批测试窗口上比较 Mode-Res、沿用最后真实物理场的 Persistence 和外推最后一个潜变量增量的 Delta-z。每条测试段至少需要 6 帧。

输出目录包含冻结缓存 `cache/cache_manifest.json`、时序模型 `forecaster.pt`、逐时距评分 `rollout_report.json` 和物理场样例 `forecast_example.npz`。缓存可用 `run --cache-manifest PATH` 复用。单独预测只需缓存和时序模型，默认从所选轨迹段的最后一帧开始。

```bash
uv run --locked --extra all python -m flow3d.cli.forecast predict \
  --cache-manifest artifacts/flow3d_demo/cache/cache_manifest.json \
  --model artifacts/flow3d_demo/forecaster.pt --horizon 2 --device cuda:0 \
  --output artifacts/flow3d_demo/future.npz
```

NPZ 的 `fields` 数组采用 `[T,C,Z,Y,X]` 布局，通道依次为 `u,v,w,p`，单位为 m/s、m/s、m/s、Pa。文件还保存流体掩码、预测起点、物理秒和无量纲对流时间。用 `--trajectory` 和 `--origin-step` 可选择缓存中的其他预测起点。

#### G2 十步验证与条件预测

以下命令在仓库根目录的 Bash 中运行。示例复用已登记的 G0 审核和下游划分，`g0_audit.json` 与 `split_manifest.json` 应在同一目录。Stage 1 原始数据目录用于核对训练来源，新的 HDF5 目录提供下游轨迹。每个候选使用独立的新缓存目录，仅编码训练与验证祖先。

```bash
py=.venv/bin/python
archive="${FLOW3D_ARCHIVE_ROOT:-artifacts/model}"
stage1="$archive/g1_ab_plateau_20261123"
data="${FLOW3D_DATASET_DIR:-datasets/world_model}"
split="$archive/g2_tenstep_v1/data/split_manifest.json"
out=artifacts/g2_quickstart

for head in head_a head_b; do
  case "$head" in
    head_a) digest=5e1e2b36988ef0d30795a6bbf336faab3906247be456196cf9f80d48bda21429 ;;
    head_b) digest=493e1239be8948c17330df8f2955b360f32838f596aab45b4a64e7a112518366 ;;
  esac
  "$py" -m flow3d.cli.export_g2_cache \
    --checkpoint-dir "$stage1/validation_extension_2300/$head" --stage1-data-dir "$stage1/data" \
    --dataset-dir "$data" --split-manifest "$split" --expected-checkpoint-sha256 "$digest" \
    --out-dir "$out/$head/cache" --device cuda:0 || break
  "$py" -m flow3d.cli.forecast run --model channelwise \
    --cache-manifest "$out/$head/cache/cache_manifest.json" --dataset-dir "$data" \
    --out-dir "$out/$head/probe" --eval-split val --history 4 --train-horizon 2 --horizon 10 \
    --origin-stride 10 --epochs 12 --batch-size 4 --lr 0.005 --seed 42 --device cuda:0 --no-example || break
done
```

两个 `probe/rollout_report.json` 记录相同验证起点上逐时距的速度与压力 RMSE，以及 Persistence、Delta-z 的结果。按预先登记的第十步规则选头后，将下例的 `selected_head` 设为对应目录名。Clean/Query Mode-Res 使用缓存中的工况和历史帧，同时预测潜变量与背景统计量 `b`。

```bash
selected_head=head_a  # 按本次验证选择 head_a 或 head_b
cache="$out/$selected_head/cache/cache_manifest.json"
"$py" -m flow3d.cli.forecast run --model clean-query \
  --cache-manifest "$cache" --dataset-dir "$data" --out-dir "$out/clean_query" \
  --eval-split val --history 4 --train-horizon 2 --horizon 10 --origin-stride 10 \
  --epochs 6 --batch-size 2 --lr 0.0002 --seed 42 --device cuda:0

"$py" -m flow3d.cli.forecast predict --cache-manifest "$cache" \
  --model "$out/clean_query/forecaster.pt" --split val --trajectory re40k_wm_50steps \
  --origin-step 855 --horizon 10 --device cuda:0 --output "$out/clean_query/re40k_from_855.npz"
```

最后一条命令只需冻结缓存及其配套的时序权重，从第 855 步的历史窗口滚动生成第 856 至 865 步的四通道 SI 流场。

**条件数据的兼容性。** 推理需要已知、有效的物理步长（秒）和对流步长（CTU）。后者可直接给定，也可由 `dt_phys_s × |u0_m_s| / diameter_m` 计算。旧 JSON 若在缺少参考速度时曾把秒数写进 `dt_ctu`，请从源时间轴补正，无法核实时将其设为 `null`。条件编码器可表示缺失步长，滚动预测会要求补齐。

带动作的缓存保存其外源声明 `extra_metadata.exogenous = true`，只在动作已知且发布时间早于或等于预测起点时使用。旧缓存若缺少这项声明，可在 `predict` 命令中加 `--dataset-dir "$data"`。读取器按冻结哈希核对原始 G0 资料、动作值、单位和时间轴，在内存中恢复声明，已有时序模型仍可使用原缓存。直接传入的条件字典须显式声明外源动作。

### 2. 最小纯 NumPy 环境（验证 R0 + R1 契约与物理算子）

基础契约和差分算子可在 NumPy 环境中验证。HDF5 完整准入需要 `.[data]` 中的 h5py。

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/flow3d/test_contracts.py tests/flow3d/test_normalization.py tests/flow3d/test_axes_and_geometry.py tests/flow3d/test_physics_operators.py -q
python -m flow3d.cli.inspect_data --help
# 安装 CLI 入口后也可直接运行：flow3d-inspect --help
```

运行云端或本地 G0 数据探针（云端请先复制 `configs/flow3d/data.cloud.example.yaml` 为 `configs/flow3d/data.cloud.yaml` 并调整路径）：

```bash
python -m flow3d.cli.inspect_data --config configs/flow3d/data.yaml --strict
# 只检查已挂载的多 Re 数据集时，将路径替换为本机目录
python -m flow3d.cli.inspect_data --path "${FLOW3D_DATASET_DIR:-datasets/world_model}" --strict
```

认证 C04 四帧基准时，在配置中填写从受信发布记录取得的 `c04_benchmark_sha256`，或为单文件检查传入 `--expected-sha256`。缺少该值的有效文件标记为 `UNVERIFIED`。

Stage 1 的全尺寸设备、精度和梯度检查可在指定 GPU 上运行。

```bash
python scripts/smoke_flow3d_stage1.py --device cuda:0 --amp --shape 1 1 64 96 192
```

运行存量 `src/stage1/` 3D DC-AE 烟雾脚本（需要 `.[torch]` 或 `.[all]`）：

```bash
python scripts/smoke_stage1.py
```

没有 PyTorch 时，模型模块仍可被导入，但实例化会给出明确的安装提示；规范化、几何、G0 数据探针与物理算子均可独立运行。

## 目录结构

```text
HydroDisturb-WorldModel/
  docs/
    FlowWorld3D_V1_Development_Design.md      # V1.3（路线 A）完整工程设计文档
    FlowWorld3D_AI_Coding_R1_Prompt.md        # R1 / G0 任务提示词
    FlowWorld3D_AI_Coding_R2_Prompt.md        # R2 / G1 Stage 1 结构提示词
    FlowWorld3D_Future_State_Forecast.md      # 历史四帧推理与留出轨迹预测
    FlowWorld3D_Validation_Calibration_20261124.md  # 分工况验证与独立重放
    Flow3D_G41_*.md .. Flow3D_G49_*.md        # G41–G49 实验设计与验证报告
    Flow3D_V132_架构文献评估_20261202.md       # V1.3.2 架构与文献依据
    FlowWorld3D_V1_3_*.drawio                 # 架构路线图（V1.3.2–V1.3.5）
    g0_inspection_report.json                 # G0 数据实测报告
  configs/
    stage1.yaml                               # 存量 Stage 1 原型配置
    flow3d/
      data.yaml                               # 3 套 3D CFD 数据源与物理常数配置
      data.cloud.example.yaml                 # 云端 Linux 数据路径模板与白名单
      stage1.yaml / stage1.blackwell.yaml     # 正式 Stage 1 训练与单卡硬件模板
      g43_rollout_design.yaml .. g49_stage1_velocity.yaml  # G43–G49 实验配置
  src/
    flow3d/                                   # V1.3 正式三维主命名空间
      __init__.py
      contracts.py                            # StateSpec3D, Flow3DConditions, SampleProvenance, Flow3DBatch
      data/                                   # adapters, dataset, fixtures, inspect, interventions, latent_cache, normalization, schema, splits, stage1_sources
      metrics/                                # reconstruction, rollout
      models/                                 # clip_text, conditions, dc_ae3d, dynamics, flow_matching, heads, probe, spatial_transformer
      physics/                                # boundary, cylinder_wall, operators, readout, torch_operators, wall_attribution, wall_layers
      training/                               # artifact, dynamics, field_losses, flow_matching, forecast, probe, rollout_objective, tensorboard, trainer
      cli/                                    # inspect_data, forecast, predict_from_history, export_g2_cache, train_flow_matching, export_evaluation_cache, evaluate_g3
    stage1/                                   # 既有 V1 兼容层与原子检查点/manifest 底座
  tests/
    flow3d/                                   # R1–G52 及 Stage 1/2 单元测试与回归套件
    test_*.py                                 # 既有基础兼容测试
  scripts/                                    # Stage 1/2 训练、基准与 G41–G52 实验/核验脚本
```

## 检查点与 Stage 2 绑定

训练时使用 `CheckpointManager.save_checkpoint(...)` 按 epoch 和 step 保存文件。同一步重复保存时，已有文件保留，调用方使用保存方法返回的路径绑定缓存。`is_best=True` 会更新带 SHA-256 的 `*_best.json` 指针。恢复时传入同一个 `CheckpointContract`，任何 latent layout、normalizer 或数据清单不一致都会直接拒绝。

```python
from stage1.io.checkpoint import CheckpointContract, CheckpointManager, sha256_file

contract = CheckpointContract(
    latent_layout="B,T,C,Z,Y,X",
    latent_shape=(256, 8, 12, 24),
    normalizer_version="normalizer.flow3d.si.v2",
    dataset_manifest_sha256=sha256_file("dataset/manifest.json"),
    extra={"latent_contract_version": "latent.flow3d.v2", "latent_norm": "group_norm",
           "spatial_output_norm": "none"},
)
manager = CheckpointManager("checkpoints", contract=contract)
weights = manager.save_checkpoint(epoch, global_step, model, optimizer, scheduler, scaler, is_best=True)
```

导出器应在 `model.eval()` 下生成 `z_clean`，将索引和分片写入单独的版本目录。JSON 索引保存实际编码 checkpoint 的 `checkpoint_sha256`、该 checkpoint 内的 `contract_sha256` 和有序的 `shards` 相对路径列表。索引可包含样本与轨迹映射，整个文件都计入哈希。分片写完后发布 manifest，随后保持该目录只读。

```python
import json
from pathlib import Path

cache_dir = Path("exports/run_001").resolve()
manifest = cache_dir / "cache_manifest.json"
# shard_names 由实际加载 weights 的导出器按分片写入顺序记录
index = {
    "checkpoint_sha256": sha256_file(weights),
    "contract_sha256": manager.verify_checkpoint(weights, expected_contract=contract)["contract_sha256"],
    "shards": shard_names,
}
(cache_dir / "index.json").write_text(json.dumps(index), encoding="utf-8")
manager.create_frozen_manifest(weights, cache_index="index.json", output_path=manifest)

# Stage 2 使用来自本次数据集与模型配置的预期契约
verified = manager.verify_frozen_manifest(manifest, expected_contract=contract)
index_path = verified["cache_index_path"]
shard_paths = verified["shard_paths"]  # 与索引中的顺序一致
```

v1 manifest 只有 checkpoint 元数据。旧缓存若包含按星号量计算的 `b`、步号生成的时间或默认祖先 ID，应从核验后的源文件重新导出。只有使用相同单位、时间、来源和 checkpoint，并持有完整导出记录的缓存，才可直接生成索引并发布 v2 manifest。
