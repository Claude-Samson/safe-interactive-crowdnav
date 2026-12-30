# SICNav / SICNav-Diffusion 技术分析与后续优化路线

> 目标仓库：\`Claude-Samson/safe-interactive-crowdnav\`  
> 上游仓库：\`sepsamavi/safe-interactive-crowdnav\`  
> 审查分支：\`master\`  
> 审查锚点：\`c702fb8ac9ba6439ca61da7dde68b8524bbc6a1f\`  
> 审查日期：2026-12-30  
> 审查方式：基于仓库源码、配置和入口脚本的静态技术审查；本轮未运行仿真或性能测试。

---

## 1. 结论摘要

**SICNav 最值得继承的是“显式建模其他交通参与者对 Ego 决策的响应”这一交互规划思想，而不是现有的单体 KKT-NLP 求解实现。**

仓库包含三个相互关联的技术部分：

1. **SICNav（T-RO 2024）**：以 ORCA 为行人响应模型，将行人下层优化问题的 KKT 条件嵌入 Ego 的 MPC，形成双层交互规划。
2. **SICNav-Diffusion（RA-L 2025）**：在 SICNav 框架中加入 MID/JMID 多模态行人轨迹预测，并使用轨迹样本权重和预测一致性约束融合预测与 ORCA 响应。
3. **CrowdSimPlus**：提供 ORCA、Social Force Model（SFM）、静态障碍物和强化学习策略等仿真能力。

本轮核验发现：fork 的 \`master\` 与上游 \`master\` 的递归 Git Tree SHA 完全相同（均为 \`c702fb8...\`），即当前 fork 尚无相对于上游的代码差异。本文件是计划在 fork 中新增的第一份技术分析与路线文档。

### 总体判断

| 维度 | 判断 | 说明 |
|---|---|---|
| 交互建模思想 | 高价值 | Ego 轨迹通过 ORCA 约束影响行人响应，而非仅把行人预测当作固定障碍物 |
| 行人行为模型 | 有边界 | ORCA 是规则化避障响应，不等于完整的人类意图、心理或策略博弈模型 |
| 多模态预测 | 有价值 | MID/JMID 提供多模态轨迹样本，但当前融合方式仍有简化 |
| 双层求解方法 | 研究价值高、工程代价高 | KKT 嵌入后形成 MPCC/MPEC 型非线性规划，数值求解难度较高 |
| 实时求解 | 需要重新验证 | Acados 版本使用 SQP，而不是 SQP_RTI；迭代预算随行人数增加而下降 |
| 安全保证 | 不充分 | 多类碰撞与动力学约束采用软约束，不能把优化可行直接等同于安全 |
| L4 自动驾驶迁移 | 可迁移思想，不宜直接移植 | 行人响应建模可复用；车辆博弈、道路拓扑、车辆动力学和整车包络均需扩展 |

**建议定位：把本仓库作为交互行为响应建模和双层 MPC 的研究基线，逐步重构求解器与安全层；不要将当前实现直接作为 L4 量产规划器或重型卡车规划器。**

---

## 2. 核心规划算法：MPC + Bilevel Optimization

### 2.1 传统 MPC 与 SICNav 的区别

传统预测式 MPC 通常把其他参与者的未来轨迹作为外部输入：

\[
\text{Ego Plan} \rightarrow \text{固定的 Agent Prediction}
\]

这种处理隐含假设：Ego 改变自己的轨迹，不会改变其他参与者的运动响应。

SICNav 的关键变化是：

\[
\text{Ego Plan} \leftrightarrow \text{Human Response}
\]

Ego 的候选轨迹进入行人的 ORCA 避障约束；行人根据该约束选择响应速度；响应后的行人状态又影响 Ego 的碰撞风险和后续轨迹。因此，规划器能够评估“我这样走，对方会如何反应”。

这比简单地把行人预测轨迹外推后作为动态障碍物更接近交互式规划。

### 2.2 下层问题：行人的 ORCA 响应优化

对每个行人 \(i\)，代码构造一个以期望速度为目标的优化问题。其基本形式可以写成：

\[
\min_{v_i,\xi_i}
\quad
\|v_i-v_i^{\mathrm{pref}}\|_2^2
+\rho_\xi \xi_i^2
\]

约束包括：

- 与其他行人之间的 ORCA 避障半空间；
- 与 Ego 之间的 ORCA 避障半空间；
- 与静态障碍物之间的 ORCA 约束；
- 行人最大速度约束；
- ORCA 松弛变量非负约束。

其中 \(v_i^{\mathrm{pref}}\) 由行人当前状态和目标位置决定，\(\xi_i\) 用于在约束冲突时放松部分 ORCA 避障约束。

SICNav-Diffusion 进一步加入行人加速度限制及其松弛变量：

\[
\|v_i-v_i^{\mathrm{cur}}\|_2^2
\leq (a_i^{\max}\Delta t)^2+\xi_i^a
\]

相应目标函数增加加速度松弛惩罚。源码中的示例权重为 ORCA 松弛项 100、加速度松弛项 50。

这里需要准确理解：**ORCA 不是一个神经网络预测器，而是一个显式的行为响应优化模型。** 它假设行人倾向于朝目标运动，同时遵循互惠避障规则。

### 2.3 上层问题：Ego 的 MPC

上层 MPC 同时优化：

- Ego 的状态轨迹和控制序列；
- 各行人的响应速度；
- 行人下层优化对应的拉格朗日乘子。

Ego 的目标仍然是常规 MPC 目标，例如轨迹/目标跟踪、控制代价和运动约束。行人状态则通过下层响应优化的结果进入联合预测。

因此，求解器不是先独立预测行人，再执行一个普通 MPC；它需要在同一个上层优化问题中寻找 Ego 轨迹与行人响应之间的一致解。

### 2.4 KKT 嵌入：把双层问题变成单层约束优化

对行人下层问题定义：

\[
\mathcal{L}_i(z_i,\lambda_i)
=f_i(z_i)+\lambda_i^\top g_i(z_i;X)
\]

其中 \(z_i\) 表示行人速度及松弛变量。KKT 条件包括：

**原始可行性**

\[
g_i(z_i;X)\leq 0
\]

**对偶可行性**

\[
\lambda_i\geq 0
\]

**驻点条件**

\[
\nabla_{z_i}\mathcal{L}_i(z_i,\lambda_i)=0
\]

**互补松弛**

\[
\lambda_i\odot g_i(z_i;X)=0
\]

代码将这些条件作为 Ego MPC 的约束，从而把双层优化改写为一个带互补约束的单层非线性规划。

需要注意：

1. KKT 条件是下层最优响应的必要条件；当下层问题满足凸性及适当约束资格条件时，才可以进一步作为全局最优响应的刻画。
2. 互补约束本身是非凸、非光滑的，形成 MPCC/MPEC 数值求解问题。
3. 因此，**KKT 嵌入解决了双层问题的表达问题，却没有自动解决数值求解问题。**

### 2.5 它是不是完整的多智能体博弈？

不是。更准确的定位是：

**ORCA 行为响应驱动的 Bilevel Interactive MPC。**

它有以下交互：

- 行人会根据 Ego 的预测运动调整避障速度；
- 行人与行人之间通过 ORCA 互惠避障约束发生耦合；
- Ego 规划会考虑这些响应对自身轨迹的影响。

但它没有显式建立完整的心理意图、社会规范推理或一般形式的 Nash/Game-theoretic 策略博弈。其他行人的响应主要由 ORCA 规则决定，而不是通过学习或推理得到任意策略。

因此，后续迁移到自动驾驶时，不应该把 ORCA 当成所有交通参与者的统一行为模型。

---

## 3. SICNav-Diffusion：多模态预测如何进入交互规划

SICNav-Diffusion 没有抛弃 SICNav 的 KKT 交互框架，而是在行人响应模型外增加 MID/JMID 轨迹预测。

### 3.1 预测模块

仓库集成了 MID 系列扩散式轨迹预测实现，并支持独立行人预测和联合多行人预测。预测输入包括历史行人位置以及机器人历史位置；仿真配置中使用：

| 配置 | 默认值 |
|---|---:|
| 环境时间步长 | 0.25 s |
| 历史帧数 | 6 |
| 预测时域 | 8 步（2 s） |
| 保留预测样本数 | 15 |
| 仿真行人数 | 3 |
| MPC 时域 | 4 步（1 s） |

MID/JMID 输出多条可能的未来轨迹，而不是单条确定性轨迹。

预测器还根据邻近关系选择与机器人相关的行人簇；不在选定簇中的行人采用常速度外推。这意味着当前预测模块仍然有明确的场景规模和邻域范围假设。

### 3.2 预测与 ORCA 响应的融合

代码中的融合主要包括三部分：

1. 根据 ORCA 优化得到的行人下一步位置，计算其与预测样本的距离；
2. 通过距离构造并归一化样本权重，并可将上一时刻的 log-weight 继续带入下一时刻；
3. 使用加权后的未来预测位置更新行人的目标位置，使 ORCA 的期望速度方向能够反映预测得到的行为意图。

联合预测模式会根据所有行人的联合位置计算样本权重；独立预测模式则分别计算每个行人的权重。

此外，MPC 中加入了行人 ORCA 预测轨迹与 MID 样本之间的软一致性约束，避免 ORCA 响应无约束地偏离预测样本云。

### 3.3 需要避免的误解

SICNav-Diffusion 并不等于“扩散模型直接输出 Ego 的交互规划轨迹”。

它的实际分工是：

- MID/JMID：提供多模态行人未来轨迹候选；
- ORCA：提供规则化的行人避障响应；
- KKT：将 ORCA 响应条件嵌入 Ego MPC；
- Acados：求解最终的联合 MPC 优化问题。

目前的预测样本权重主要由轨迹距离构造，并结合历史权重更新。它不是一个经过概率校准的完整 Bayesian Intent Belief 模型。多模态预测也没有被直接转化为严格的机会约束或风险保证。

**后续最值得增强的是：保留多模态分支，不要过早把相互排斥的行为模式压缩成单一加权平均目标。**

---

## 4. 求解器审查：为什么建模有价值，但现有求解器不够理想

### 4.1 SICNav 原始实现：CasADi Opti + IPOPT

核心实现位于：

- \`sicnav/policy/campc.py\`
- \`sicnav/utils/mpc_utils/mpc_env.py\`
- \`sicnav/utils/mpc_utils/orca_casadi.py\`

主要特点：

- 使用 CasADi 构造符号动力学、目标函数和约束；
- 使用 IPOPT 求解上层联合 NLP；
- 将行人 KKT 条件展开为上层约束；
- 使用 warm-start 生成初始行人响应、乘子和 Ego 轨迹；
- 对多类约束使用 slack penalty。

原始上层 IPOPT 配置允许较高的最大迭代次数（代码默认设置为 250），但这并不意味着实时性或稳定性有保证。问题规模会随着行人数量、MPC 时域、ORCA 约束数量及乘子数量迅速增长。

更重要的是，KKT 互补约束使问题成为 MPCC/MPEC。直接交给通用 NLP 求解器，容易受到以下因素影响：

- 互补约束的非光滑性和约束资格条件失效；
- 乘子尺度与原始变量尺度差异；
- 活跃约束集在相邻 MPC 周期之间发生变化；
- 初值对求解结果和收敛速度敏感；
- 多个行人的约束耦合导致稀疏结构难以充分利用。

### 4.2 SICNav-Diffusion：Acados SQP + HPIPM

Acados 实现位于：

- \`sicnav/utils/mpc_utils/sicnav_acados/campc_acados_opt.py\`
- \`sicnav_diffusion/policy/sicnav_acados.py\`

代码采用：

| 配置项 | 当前实现 |
|---|---|
| NLP 求解器 | SQP |
| QP 求解器 | FULL_CONDENSING_HPIPM |
| Hessian | EXACT |
| 正则化 | PROJECT |
| 积分类型 | DISCRETE |
| QP warm start | 开启 |
| Acados 版本 | README 指定 v0.2.6 |

需要特别指出：虽然仓库强调实时求解，但当前配置选择的是 \`SQP\`，不是 \`SQP_RTI\`。因此不能把它直接描述成已经采用实时迭代（RTI）的 MPC 求解架构。

在非仿真配置下，代码根据行人数硬编码不同的 NLP/QP 最大迭代次数。例如使用 MID 时，1、2、3、4 个行人的 NLP 最大迭代次数分别约为 10、8、4、3 次。这反映出问题规模增长带来的求解压力，但有限迭代次数本身并不能证明求解结果满足全部最优性条件。

当前成功判据还需要进一步审计：代码主要检查 \`residuals[1:3]\` 是否小于 \(5\times10^{-2}\)。如果使用的 Acados 版本按标准顺序返回 stationarity、equality、inequality、complementarity residual，那么当前切片没有显式检查 stationarity 和 complementarity 两项。后续必须针对实际 Acados 版本核对 residual 顺序，并对四项残差分别设置验收阈值。

### 4.3 最核心的数值问题：把互补约束直接交给通用 NLP/SQP

现有方法的瓶颈不是 ORCA 公式本身，而是 KKT 展开后的整体优化结构。

建议把求解问题重新分层：

- 下层：保持凸的行人响应优化，使用专门的 QP/SOCP 求解器；
- 响应映射：通过 KKT 隐式微分或活跃集灵敏度计算响应对 Ego 决策的导数；
- 上层：采用结构化、稀疏的 SQP/RTI-MPC；
- 安全层：独立检查碰撞和动力学安全条件，不依赖优化目标中的软惩罚。

这样可以避免在每个上层 NLP 中直接显式优化大量互补乘子，同时保留 Bilevel Optimization 的建模思想。

### 4.4 安全约束不是硬安全保证

这是迁移到 L4 前必须优先处理的问题。

在 Acados OCP 构造中：

- 机器人与行人的碰撞约束属于 state constraints，当前设置为 slacked；
- 静态障碍物碰撞约束当前设置为 slacked；
- 机器人输入状态相关约束（包括加速度约束）当前设置为 slacked；
- MID 样本一致性约束也设置为 slacked；
- Ego 输入边界以及 KKT 相关约束则按当前代码配置为硬约束。

原始 CasADi Opti 实现中，默认 \`soft_constraints=true\`，也会对状态、输入状态和 KKT 约束引入惩罚型松弛变量。

因此，**优化器返回成功，不代表机器人-行人碰撞约束或静态障碍物约束一定严格满足。** 必须区分“优化问题求解成功”和“最终动作通过独立安全验证”。

### 4.5 Warm-start 和 fallback 的边界

仓库包含：

- 前一周期轨迹平移；
- ORCA 行人响应 warm-start；
- 失败后使用已有初值或上一周期解；
- 最终 emergency brake 分支。

但当前模型设置为 kinematic/unicycle。fallback 分支对 \`dyn_type == 'dynamic'\` 明确抛出 \`NotImplementedError\`。这说明现有 fallback 还不能直接支持动态车辆模型。

对于真实 L4 车辆，fallback 必须基于真实动力学、制动能力和整车包络重新设计，而不是沿用当前行人导航机器人的减速逻辑。

---

## 5. 面向 L4 自动驾驶的主要迁移边界

### 5.1 行人模型可以借鉴，不能泛化为所有 Agent

建议按交通参与者类型拆分响应模型：

| Agent 类型 | 推荐的响应模型方向 | SICNav 中可复用的部分 |
|---|---|---|
| 行人 | ORCA、SFM、学习式意图/响应模型 | ORCA 下层优化、KKT 嵌入、多模态预测融合 |
| 非机动车 | 速度/转向约束 + 规则/学习式响应 | 响应优化接口、风险约束 |
| 普通乘用车 | IDM、MOBIL、让行/抢行、Gap Acceptance | Bilevel 建模结构、响应灵敏度 |
| 相邻车道车辆 | 换道意图、让行、并线响应模型 | 候选 Ego 轨迹与 Agent 响应耦合 |
| 路口车辆 | 通行优先级、让行博弈、交互式预测 | 多 Agent 响应和闭环 MPC 框架 |

不建议直接对车辆套用行人 ORCA。车辆行为受到车道拓扑、交通规则、驾驶风格、车辆动力学和通行优先级共同影响。

### 5.2 当前 Ego 动力学不足以支持重型卡车迁移

当前 \`MPCEnv.gen_kin_model\` 使用的是 unicycle/kinematic 运动模型，状态包含位置、航向的 sin/cos 表示、速度和角速度等变量，控制量为线速度和角速度。

它没有显式建模：

- 轮胎侧向力和轮胎饱和；
- 横摆动力学和侧向速度；
- 牵引车与挂车之间的铰接角；
- 挂车横摆响应和内轮差；
- 高速侧向加速度、横摆率和稳定性约束；
- 牵引车与挂车的完整扫掠包络。

因此，对于 49 t 牵引半挂车（车头约 7.5 m、挂车约 13 m），尤其是 60–80 km/h 的城市道路、路口和连续弯道场景，不能直接复用当前运动学模型。

建议把 SICNav 的交互响应层与车辆动力学规划层解耦：

- 交互层负责预测行人/车辆对 Ego 候选动作的响应；
- 车辆规划层采用动态单轨模型与单节铰接挂车模型；
- 上层优化器接收动态可行的 nominal trajectory；
- 安全层检查牵引车和挂车的扫掠包络、制动距离及稳定性约束。

现有 Dynamic MINCO 或其他轨迹生成模块可以作为 nominal trajectory 来源，SICNav 的价值主要在于提供交互响应模型，而不是替代车辆动力学规划器。

### 5.3 几何安全模型需要升级

当前代码中机器人-行人碰撞主要使用圆形组合半径；静态障碍物约束也主要使用圆形机器人近似。源码中存在 capsule 形式的几何约束实现，但相关替代路径在当前主调用中并未启用。

对重型车辆而言，必须升级为：

- 牵引车与挂车多刚体几何；
- 预测时域内的 swept-volume 检查；
- 路沿、道路边界和静态障碍物的整车包络约束；
- 铰接角和挂车 off-tracking 约束；
- 预测不确定性下的鲁棒安全裕度。

不能仅通过增大一个圆形半径来近似 20.5 m 级整车的转弯包络。

---

## 6. 后续优化路线

建议按以下阶段推进，先建立可信基线，再重构求解器，最后扩展 Agent 和车辆模型。

### Phase 0：基线冻结与可复现实验

**目标：** 把上游 SICNav 和 SICNav-Diffusion 固定为可比较的参考实现。

工作项：

1. 固定 Python、PyTorch、CasADi、Acados、HPIPM 和 MID/JMID 权重版本。
2. 固定 CrowdSimPlus 场景、随机种子、行人数和预测样本数。
3. 分别复现 MPC-CVMM、SICNav ORCA-KKT、SICNav-Diffusion。
4. 记录每周期求解耗时、NLP/QP 迭代数、求解状态、KKT 残差、约束违反、fallback 次数和碰撞结果。
5. 为 ORCA 几何、KKT 残差、warm-start、预测样本权重和碰撞检查建立独立测试。

**阶段门禁：** 三种基线能在固定场景和固定配置下重复运行；求解成功率和安全指标有可追溯日志。没有完成基线复现前，不改动核心模型。

### Phase 1：交互建模与求解器解耦

**目标：** 保留 Bilevel 思想，但不再让行为模型、MPC 和求解器实现互相耦合。

建议抽象出以下接口：

- \`AgentState\`：统一交通参与者状态；
- \`PredictionProvider\`：提供多模态轨迹样本、权重和不确定性；
- \`BehaviorResponseModel\`：给定 Agent 状态和 Ego 候选轨迹，返回响应轨迹；
- \`ResponseSolver\`：求解下层凸优化并返回 primal/dual/residual；
- \`InteractiveMPC\`：求解 Ego 的上层规划；
- \`SafetyFilter\`：对最终控制动作进行独立安全检查。

ORCA 应作为第一个 \`BehaviorResponseModel\`，不再把 ORCA 的具体变量结构写死在整个 MPC 状态和控制向量中。

**阶段门禁：** 保留原始 SICNav 的数值结果作为 reference；新增接口能够独立运行 ORCA 响应问题，并输出可审计的原始变量、对偶变量和残差。

### Phase 2：重构 Bilevel 求解器

**目标：** 解决当前 KKT-MPCC 单体 NLP 的数值和实时性瓶颈。

优先方案：

1. 将行人下层响应整理为凸 QCQP/SOCP；对于适合的约束结构，可将速度圆约束多边形化，形成标准 QP。
2. 使用专用 QP/SOCP 求解器求解下层响应，而不是依赖通用 NLP 反复求解。
3. 通过 KKT 隐式微分或活跃集灵敏度获得响应对 Ego 轨迹的导数。
4. 上层使用稀疏 multiple-shooting SQP；在满足实时条件时再切换到 SQP-RTI。
5. 使用 partial condensing、结构化 warm-start、变量尺度归一化和信赖域控制。
6. 对活跃集变化、下层退化和响应不可行增加显式状态处理。
7. 将 IPOPT、现有 Acados SQP、Acados SQP-RTI 和 QP/SOCP 响应层放在同一基准下比较。

不建议第一步就全面重写成一个更大的通用 NLP，也不建议在没有基准证据前声称某个求解器一定更快。

**阶段门禁：** 所有响应解都能报告 primal feasibility、dual feasibility、stationarity 和 complementarity；上层解能报告完整约束残差；实时性能以 P50/P95/P99 和 deadline miss 统计，不只看平均耗时。

### Phase 3：多模态预测与交互响应融合

**目标：** 从“预测样本加权平均”升级为“保留模式的交互预测”。

工作项：

1. 保留 MID/JMID 作为行人预测 baseline。
2. 统一输出 Top-K 轨迹、样本权重、协方差和模式置信度。
3. 避免把互斥模式直接压缩为单一均值轨迹；对明显不同的行为模式分别进行响应评估。
4. 研究 candidate-conditioned response：对不同 Ego 候选轨迹计算相应的行人响应，而不是只依赖观测历史生成的固定预测样本。
5. 增加行为类别或意图假设，例如 crossing、yielding、waiting、following。
6. 将预测不确定性传入机会约束、CVaR 或 scenario-based MPC，而不是仅依赖软距离约束。
7. 对样本权重进行校准和可靠性评估，明确区分模型分数与真实概率。

**阶段门禁：** 预测精度、模式覆盖率、权重校准和交互响应合理性分别评估；不能只用 ADE/FDE 证明交互规划有效。

### Phase 4：建立独立安全层

**目标：** 把“交互行为合理性”和“最终动作安全性”分开。

工作项：

1. 将最终碰撞约束、安全距离和车辆动力学可行性作为硬门禁，不能只通过代价函数惩罚。
2. 对行人和车辆预测使用鲁棒 reachable tube 或保守占据区域。
3. 加入 TTC、动态安全距离、DCBF/CBF 或可验证的安全过滤器。
4. 加入连续时间/离散采样间隔内的 swept-volume 碰撞检查。
5. 求解失败时，使用独立验证过的制动/停车策略。
6. fallback 必须支持未来的动态车辆模型，不允许保留当前 dynamic 分支的未实现状态。
7. 记录每次软约束使用量、硬约束余量和安全过滤器是否修改了 MPC 输出。

**阶段门禁：** 每个输出动作都必须经过独立安全验证；求解成功、预测合理和安全通过分别记录，不能互相替代。

### Phase 5：从行人导航扩展到道路交通参与者

**目标：** 建立多类型 Agent 响应模型，而不是把所有交通参与者都转换成 ORCA 行人。

建议按顺序增加：

1. 行人：ORCA/SFM + MID/JMID；
2. 低速车辆：IDM、Gap Acceptance、让行规则；
3. 相邻车道车辆：MOBIL/换道意图/并线响应；
4. 路口车辆：抢行、让行、通行优先级及多 Agent 响应；
5. 不确定驾驶风格：多模型假设或 belief over behavior modes。

在必要时再引入多 Agent Nash/GNE 或迭代 best-response。不要为了“交互”而把所有交通参与者都建模成一个复杂博弈；模型复杂度应该由场景和可验证收益决定。

### Phase 6：重型卡车规划集成

**目标：** 将 SICNav 的交互响应思想接入卡车规划，但保持车辆动力学和安全约束由卡车规划系统负责。

建议架构：

- 上层：卡车动态 MPC，使用动态单轨 + 单节铰接挂车模型；
- 名义轨迹：接入动态可行的 MINCO/轨迹优化结果；
- Agent 交互：行人 ORCA 响应、车辆 IDM/MOBIL/让行响应；
- 预测：MID/JMID 或自动驾驶预测模型提供多模态轨迹；
- 安全：整车扫掠包络、动态安全距离、TTC/DCBF 和制动可达性；
- 求解：结构化 SQP/RTI，必要时采用分层或分解式求解；
- fallback：基于卡车动力学与制动能力的安全停车策略。

**重要边界：** SICNav 的行人响应模型可以作为神经网络预测的补充或规则化安全响应基线，但不应替代车辆预测网络，也不能直接作为卡车的最终安全控制器。

### Phase 7：交互规划 Benchmark

**目标：** 用可复现的闭环实验验证交互建模和求解器改进。

建议建立两类场景：

**行人交互场景**

- 对向穿行；
- 横穿与 Ego 让行；
- 窄通道会车；
- 多行人汇流；
- 静态障碍物遮挡；
- 行人停顿、犹豫和突然改变目标。

**道路交通场景**

- 汇入与并线；
- 前车减速和 cut-in；
- 路口抢行/让行；
- 无保护转弯；
- 大车转弯时行人与非机动车冲突；
- 挂车内轮差和道路边界侵入。

至少比较以下方法：

1. MPC-CVMM：固定预测，不考虑交互响应；
2. SICNav ORCA-KKT：规则化交互响应；
3. SICNav-Diffusion：多模态预测 + ORCA-KKT；
4. Structured Bilevel MPC：改进后的响应求解器；
5. Safety-filtered Interactive MPC：增加独立安全过滤。

评价指标：

- 碰撞率、最小距离、TTC、动态安全距离；
- 任务成功率、通行效率、停滞/死锁率；
- 舒适性、加速度、横摆率和 jerk；
- 预测 ADE/FDE、Miss Rate、模式覆盖率；
- 交互响应合理性和让行一致性；
- KKT 四类残差、约束违反和 fallback 率；
- 求解耗时 P50/P95/P99、deadline miss 和随 Agent 数量的扩展性。

与现有验证体系衔接时，可以将固定缺陷场景纳入 Issue Regression Benchmark，将合理行为和泛化能力纳入 Behavioral Competence，将 Ego 改变动作后其他 Agent 的响应差异纳入 Interactive Competence。

---

## 7. 建议的目标代码结构

在保留原始代码作为 reference baseline 的前提下，建议逐步演化为：

- \`sicnav_core/agents/\`：行人、车辆、非机动车等 Agent 状态与类型；
- \`sicnav_core/prediction/\`：MID/JMID、外部预测器和样本管理；
- \`sicnav_core/behavior/\`：ORCA、SFM、IDM、MOBIL、让行/抢行响应；
- \`sicnav_core/bilevel/\`：下层响应问题、KKT 条件和灵敏度；
- \`sicnav_core/solvers/\`：QP/SOCP、SQP、SQP-RTI 和 warm-start；
- \`sicnav_core/vehicle_models/\`：unicycle、bicycle、tractor-trailer；
- \`sicnav_core/safety/\`：硬约束、安全过滤、reachable set 和 fallback；
- \`benchmarks/\`：场景、指标、对照组和回归结果；
- \`tests/\`：几何、动力学、KKT、求解器和闭环测试。

原有 \`sicnav/\`、\`sicnav_diffusion/\` 和 \`crowd_sim_plus/\` 暂时不做大规模重构，先通过适配器接入新接口，确保可以持续对比原始实现。

---

## 8. 优先级与近期执行顺序

| 优先级 | 工作项 | 原因 | 交付物 |
|---|---|---|---|
| P0 | 冻结并复现原始 SICNav/SICNav-Diffusion | 建立可信对照 | 可复现实验配置和指标报告 |
| P0 | KKT/MPCC 残差与安全约束审计 | 明确当前求解结果是否可信 | 独立残差和约束验证工具 |
| P1 | 下层 ORCA 凸优化接口化 | 为替换求解器做准备 | 独立 ResponseSolver |
| P1 | 隐式微分/活跃集灵敏度原型 | 降低单体 KKT-NLP 的求解压力 | Differentiable Response Layer |
| P1 | Acados SQP 与 SQP-RTI 对照 | 验证实时性路线 | 求解器 benchmark |
| P2 | MID 多模态样本保留和校准 | 避免模式均值化 | Prediction/Belief API |
| P2 | 独立硬安全过滤器 | 避免软约束被误认为安全保证 | SafetyFilter |
| P3 | IDM/MOBIL/路口响应模型 | 从 CrowdNav 扩展到道路交通 | VehicleResponseModel |
| P3 | 动态卡车模型和整车包络 | 满足重型卡车真实约束 | TractorTrailerModel |
| P4 | L4 交互闭环 Benchmark | 形成可持续验证能力 | 场景集、指标和回归门禁 |

### 近期不建议做的事情

- 不建议直接把当前 \`sicnav_acados.py\` 移植进车端作为最终规划器；
- 不建议继续堆叠更多 KKT 变量和惩罚系数来解决数值问题；
- 不建议把 ORCA 当成所有车辆和行人的统一行为模型；
- 不建议把 MID 的加权平均轨迹当成完整的多模态风险表示；
- 不建议把软碰撞约束或求解器 success status 当作安全证明；
- 不建议在没有独立基准的情况下，同时重写预测器、响应模型和上层 MPC。

---

## 9. 关键源码索引

| 文件 | 作用 |
|---|---|
| \`sicnav/policy/campc.py\` | 原始 SICNav 上层 MPC、KKT 约束嵌入、IPOPT 求解和 fallback |
| \`sicnav/utils/mpc_utils/mpc_env.py\` | 原始 MPC 状态、行人动力学、ORCA 约束和 KKT 条件 |
| \`sicnav/utils/mpc_utils/orca_casadi.py\` | ORCA 几何、行人下层优化和 warm-start |
| \`sicnav/utils/mpc_utils/constraints.py\` | 约束抽象 |
| \`sicnav_diffusion/policy/sicnav_acados.py\` | SICNav-Diffusion 的 Acados MPC 调用、warm-start 和求解状态处理 |
| \`sicnav/utils/mpc_utils/sicnav_acados/campc_acados_opt.py\` | Acados OCP、约束松弛和 SQP/HPIPM 配置 |
| \`sicnav_diffusion/utils/mpc_utils/mpc_env_new.py\` | Diffusion 版本动力学、ORCA-KKT、MID 权重和预测一致性约束 |
| \`sicnav_diffusion/utils/mpc_utils/orca_casadi_new.py\` | Diffusion 版本 ORCA 响应和下层优化 |
| \`sicnav_diffusion/JMID/mid_sim_wrapper.py\` | MID/JMID 轨迹预测接入和样本处理 |
| \`sicnav_diffusion/configs/policy.config\` | Diffusion MPC 默认配置 |
| \`sicnav_diffusion/configs/env.config\` | 仿真步长、行人数和预测配置 |
| \`simple_test.py\` | 仿真入口 |

### 论文与上游资料

- SICNav, T-RO 2024: [arXiv:2310.10982](https://arxiv.org/abs/2310.10982)
- SICNav-Diffusion, RA-L 2025: [arXiv:2503.08858](https://arxiv.org/abs/2503.08858)
- Upstream repository: [sepsamavi/safe-interactive-crowdnav](https://github.com/sepsamavi/safe-interactive-crowdnav)
- Acados: [acados project](https://github.com/acados/acados)

---

## 10. 最终技术定位

本仓库最值得保留的核心抽象是：

\[
\boxed{
\text{Ego Candidate Trajectory}
\rightarrow
\text{Other-Agent Response}
\rightarrow
\text{Interactive MPC}
}
\]

下一代实现不应把重点放在复刻当前 KKT-NLP，而应当：

1. 保留 ORCA/MID 作为行人交互建模基线；
2. 用凸响应优化和隐式灵敏度重构下层求解；
3. 用稀疏 SQP/RTI 重构上层 MPC；
4. 将预测不确定性和多模态行为显式保留；
5. 把硬安全过滤与软交互目标分离；
6. 扩展车辆响应模型、道路拓扑和重型卡车动力学。

**最终目标不是做一个更复杂的 CrowdNav，而是建立一个可扩展的 Bilevel Interactive Planning Framework：行为响应模型可替换、求解器可替换、车辆动力学可替换、安全验证独立，并且能够在统一 Benchmark 下证明每一次升级的收益。**
