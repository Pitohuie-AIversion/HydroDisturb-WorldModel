# 训练任务

在单张 RTX PRO 6000 Blackwell Server Edition 上新建 Flow3D Stage 1 训练任务时，默认从 [Blackwell 训练模板](configs/flow3d/stage1.blackwell.yaml) 开始。任务已有模型或训练配置时，用正式入口的 `--runtime-profile` 复用模板里的资源参数。数据和输出目录按本次任务指定。

原模板在 Head-A、64×96×192 网格和内存预载数据上测得。换模型、网格或硬件时，用新任务的实际负载确认批量和加载进程数。续训沿用检查点记录的全局批量和训练参数；原五卡实验的全局批量为 5。

# TensorBoard 命名

同一实验的 Stage 1 和 Stage 2 写入同一个面板运行，续训沿用原运行名。按雷诺数、模型、训练阶段、预测器层数和宽度、GPU 数、每卡批量命名，例如 `Re350000 - DC-AE - Stage 1+2 - 2 layers - width 64 - FFN 256 - 1 GPU - batch 4 per GPU`。单独训练 Stage 1 时省略预测器结构。同一配置另起实验时从第二次起追加 ` - run 02` 等序号。时间戳和随机后缀仅用于内部文件。

曲线和图片保留原指标名字，只在开头加一次 `stage1/` 或 `stage2/`。同一指标在不同运行中使用完全相同的 tag。例如 `stage2/validation/forecast_loss` 和 `stage2/step_ahead_2/midspan_xy`。横轴使用本阶段的优化器更新数，Stage 2 从自己的第 0 步计算，续训继续使用原阶段步数。

Re=350,000 DC-AE 的确定性 Stage 2 只为验证集实际支持的 H2、H8 记录分时距标量和预测切片。预测时距对比图 `stage2/validation_rmse_by_forecast_step` 从 H1 画到实际可评分的最后一步，最多 H8。模型和持平基线都用未来真值 `b`。

# 已确认的架构

以用户确认的 [FlowWorld3D V1.3.2 原图](docs/FlowWorld3D_V1_3_2_技术路线修订版.drawio) 为设计依据，按图中的模型、输入、监督和读出执行。[V1.3.5 工程图](docs/FlowWorld3D_V1_3_5_技术路线修订版.drawio) 记录 G13 确定性对照和 G15 实测。原图中的无仿射 RMSNorm、Head-B/Curl、CLIP 与条件 Flow Matching 使用自身的编解码器、缓存和时序权重做端到端开发验证。物理场潜空间 probe 的每一项监督都须核实梯度流向。

报告注明每条路径实际使用的模型、数据与证据。人工动作计划只用于接口检查，真实动作响应需成对 CFD。Re=10 万按用户决定留给后续模型盲测。改变已确认的架构设计前先与用户确认。
