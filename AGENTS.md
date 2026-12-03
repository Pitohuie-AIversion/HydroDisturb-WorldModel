# 训练任务

在单张 RTX PRO 6000 Blackwell Server Edition 上新建 Flow3D Stage 1 训练任务时，默认从 [Blackwell 训练模板](configs/flow3d/stage1.blackwell.yaml) 开始。任务已有模型或训练配置时，用正式入口的 `--runtime-profile` 复用模板里的资源参数。数据和输出目录按本次任务指定。

原模板在 Head-A、64×96×192 网格和内存预载数据上测得。换模型、网格或硬件时，用新任务的实际负载确认批量和加载进程数。续训沿用检查点记录的全局批量和训练参数；原五卡实验的全局批量为 5。

# 已确认的架构

以用户确认的 [FlowWorld3D V1.3.2 原图](docs/FlowWorld3D_V1_3_2_技术路线修订版.drawio) 为设计依据，按图中的模型、输入、监督和读出执行。[V1.3.5 工程图](docs/FlowWorld3D_V1_3_5_技术路线修订版.drawio) 记录 G13 确定性对照和 G15 实测。原图中的无仿射 RMSNorm、Head-B/Curl、CLIP 与条件 Flow Matching 使用自身的编解码器、缓存和时序权重做端到端开发验证。物理场潜空间 probe 的每一项监督都须核实梯度流向。

报告注明每条路径实际使用的模型、数据与证据。人工动作计划只用于接口检查，真实动作响应需成对 CFD。Re=10 万按用户决定留给后续模型盲测。改变已确认的架构设计前先与用户确认。
