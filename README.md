# Safe Interactive Bilevel MPC (`safe-interactive-crowdnav` Fork)

> **长期技术路线文档**：[SICNAV_ANALYSIS_AND_ROADMAP.md](./SICNAV_ANALYSIS_AND_ROADMAP.md)  
> 本 fork 保留上游 SICNav（T-RO 2024）、SICNav-Diffusion（RA-L 2025）与 CrowdSimPlus（`sicnav/`、`sicnav_diffusion/`、`crowd_sim_plus/` 零改动作为参考基线），在其上构建面向 **L4 自动驾驶与 49t 重型牵引半挂卡车** 的新一代模块化双层交互式规划框架 `sicnav_core/`。

## `sicnav_core/` 架构与 Phase 0–7 落地索引

| 阶段 | 核心能力 | 模块落点 | 关键验证结果 |
|---|---|---|---|
| **Phase 0–1** | 接口解耦、独立四类 KKT 残差与硬安全审计器 | `sicnav_core/{types,interfaces,audit,adapters}/` | 补齐 Acados 四残差检查，解耦优化状态与硬安全门禁 |
| **Phase 2** | 凸 ORCA 下层 QP/SOCP + KKT 隐式微分 + 结构化 SQP/RTI | `sicnav_core/{behavior,bilevel,solvers}/` | Python Clarabel 比单体 IPOPT 快 15–37×，KKT 残差 `6.3e-11` |
| **Wave 3.5** | C++17 零依赖 Goldfarb-Idnani QP + Full-Condensing SQP/RTI | `sicnav_core/cpp/`、`cpp_bilevel_mpc.py` | **Mean P50 = `0.07 ms`**（$N=3$ 比 IPOPT 快 **8,088×**，$N=6$ 仅 `0.13 ms`），KKT **`1e-15`** |
| **Phase 3** | 多模态互斥意图保留、温度校准、在线贝叶斯信念与 Scenario/CVaR | `sicnav_core/prediction/` | 累计概率分支保留 + C++ 分支加速（`1.3–5.9 ms`），避免互斥模式均值化 |
| **Phase 4** | 连续时间 swept-volume、TTC、DCBF-QP 与双车型制动 fallback | `sicnav_core/safety/` | 15/15 全成功 0 碰撞 0 fallback，支持 `kinematic` / `dynamic` 车型 |
| **Phase 5** | 道路车辆可微响应（IDM + MOBIL/Gap Acceptance + 路口 TTA 博弈） | `sicnav_core/behavior/road_agent_response.py` | 反事实并线交互响应增量 **`4.733 m/s²`**，支持驾驶风格贝叶斯推断 |
| **Phase 6–7** | 49t 牵引半挂（20.5 m）8 维动态单轨铰接模型、8 圆扫掠包络与 C++17 连续 SQP-RTI + RSS 制动可达性 | `sicnav_core/vehicle_models/`、`truck_bilevel_sqp.hpp`、`cpp_truck_mpc.py` | 6 类 L4 场景 30/30 全成功 0 碰撞 0 越界；C++17 重卡 RTI **`0.08–0.15 ms`**（P95 ≤ `0.18 ms`，提速 310×–1,011×），通过前车 `-5 m/s²` 急刹对抗测试 |
| **Wave 6 (C+D)** | 16 场景对抗长尾回归门禁（VRU 非合作 CV 惯性管 + 重卡斑马线 RSS）与原生 C++17 $O(N)$ Riccati Mehrotra-IPM 稀疏 OCP | `sparse_riccati_ocp.hpp`、`sparse_ocp.py`、`adversarial_regression_suite.py`、`long_horizon_scaling_benchmark.py` | **16/16 PASS**（0 碰撞、连续扫掠间隙严格 $\ge +0.01\text{ m}$、P95 ≤ `0.27 ms`）；$N=4\dots 40$ 实测 $\beta = \mathbf{1.01}$，在 $N=40$ 仅 **`0.766 ms`**（快于全凝聚 GI `1.68×`、Clarabel `3.68×`、OSQP `63.2×`） |
| **Wave 7** | 49t 重卡长时域 SQP-RTI 直接集成 $O(N)$ Sparse Riccati-IPM（10D/11D 弹性恢复 + 数据标定 `auto` 路由 $N\ge 45$） | `truck_bilevel_sqp.hpp`、`cpp_truck_mpc.py`、`truck_long_horizon_rti_benchmark.py` | $N=8\dots 56$（2 s–14 s）21/21 闭环全成功 0 碰撞；端到端 $\beta=\mathbf{0.91}$，在 $N=48\text{–}56$ 反超稠密凝聚（`2.03 ms` vs `2.44 ms`），`auto` 全时域下包络最优 |

### 快速验证与基准复现（Python 3.10+）

```bash
# 1. 编译 C++17 亚毫秒双层与 O(N) Riccati-IPM 内核（生成 sicnav_core/cpp/lib_sicnav_bilevel.so）
python sicnav_core/cpp/build.py --force

# 2. 运行全部 43 项单元测试（涵盖解析雅可比、KKT 隐式微分、C++ 对拍、多模态、硬安全层、49t 重卡、16 场景对抗门禁与长时域 O(N) 重卡 SQP-RTI）
PYTHONPATH=. pytest -v tests/

# 3. 运行各阶段统一 Benchmark
PYTHONPATH=. python benchmarks/phase0_2_benchmark.py --no-ipopt
PYTHONPATH=. python benchmarks/wave4_multimodal_safety_benchmark.py
PYTHONPATH=. python benchmarks/phase5_7_l4_benchmark.py
PYTHONPATH=. python benchmarks/adversarial_regression_suite.py
PYTHONPATH=. python benchmarks/long_horizon_scaling_benchmark.py
PYTHONPATH=. python benchmarks/truck_long_horizon_rti_benchmark.py
```

### 已验证基准报告
- **Phase 0–2 + C++17 求解器对比**：[benchmarks/results/phase0_2_report.md](./benchmarks/results/phase0_2_report.md)
- **Wave 4 多模态保留 + 独立硬安全滤波对比**：[benchmarks/results/wave4_report.md](./benchmarks/results/wave4_report.md)
- **Phase 5–7 L4 道路交通与 49t 重卡交互基准**：[benchmarks/results/phase5_7_l4_report.md](./benchmarks/results/phase5_7_l4_report.md)
- **Wave 6 (C) 16 场景对抗长尾回归报告**：[benchmarks/results/adversarial_regression_report.md](./benchmarks/results/adversarial_regression_report.md)
- **Wave 6 (D) 长时域 $N=4\dots 40$ 稀疏 vs 稠密凝聚缩放报告**：[benchmarks/results/long_horizon_scaling_report.md](./benchmarks/results/long_horizon_scaling_report.md)
- **Wave 7 49t 重卡长时域 SQP-RTI 混合后端集成报告（$N=8\dots 56$）**：[benchmarks/results/truck_long_horizon_rti_report.md](./benchmarks/results/truck_long_horizon_rti_report.md)

---

# Upstream: SICNav and SICNav-Diffusion
This repository contains the code base for our 2024 IEEE Transactions on Robotics (T-RO) paper introducing *SICNav: Safe and Interactive Crowd Navigation using Model Predictive Control and Bilevel Optimization* and our 🆕 followup 2025 IEEE Robotics and Automation Letters (RA-L) paper *SICNav-Diffusion: Safe and Interactive Crowd Navigation with Diffusion Trajectory Predictions*. ⚡️The new code uses the Acados solver to allow using SICNav in real-time⚡️.

### Simulator
This code-base also includes the **CrowdSimPlus** simulator. CrowdSimPlus is based on OpenAI gym and is an extension of CrowdSim ([Repo](https://github.com/vita-epfl/CrowdNav), [Paper](https://arxiv.org/abs/1809.08835)), with the follwing added features:
- Static obstacles to allow for more realistic dense scenarios.
- Social Forces Model (SFM) policy to simulate human agents, in addition to the original Optimal Reciprocal Collision Avoidance (ORCA) policy. These policies can be found under `crowd_sim_plus.envs.policy`.
- [Stable Baselines 3 (SB3)](https://stable-baselines3.readthedocs.io/en/master/) integration for Reinforcement Learning (RL) methods.

## SICNav Paper T-RO 2024

**[`Website`](http://sepehr.fyi/projects/sicnav) | [`Repo`](https://github.com/sepsamavi/safe-interactive-crowdnav) | [`IEEE Xplore`](https://ieeexplore.ieee.org/document/10726864)| [`arXiv`](https://arxiv.org/abs/2310.10982) | [`Video`](https://tiny.cc/sicnav_overview)**

<p align="center">
    <img style="padding: 0px 0 50px 0" src="./docs/problem_overview_rasterized.png" width="400">
    <img src="./docs/case_1_vid.gif" width="600">
</p>


```bibtex
@article{samavi2024sicnav,
  author={Samavi, Sepehr and Han, James R. and Shkurti, Florian and Schoellig, Angela P.},
  journal={IEEE Transactions on Robotics},
  title={SICNav: Safe and Interactive Crowd Navigation using Model Predictive Control and Bilevel Optimization},
  year={2024},
  volume={41},
  number={},
  pages={80-818},
  doi={10.1109/TRO.2024.3484634},
  url={https://arxiv.org/abs/2310.10982}}
```

## SICNav-Diffusion Paper RA-L 2025 (in press)
**[`Website`](http://sepehr.fyi/projects/sicnav_diffusion) | [`Repo`](https://github.com/sepsamavi/safe-interactive-crowdnav) | [`arXiv`](https://arxiv.org/abs/2503.08858) | [`Video`](https://tiny.cc/sicnav_diffusion)**

<p align="center">
    <img style="padding: 0px 0 0px 0" src="./docs/block_diagram_2_anonym.png" width="500">
</p>

```bibtex
@article{samavi2025sicnavdiffusion,
      author={Sepehr Samavi and Anthony Lem and Fumiaki Sato and Sirui Chen and Qiao Gu and Keijiro Yano and Angela P. Schoellig and Florian Shkurti},
      journal={IEEE Robotics and Automation Letters (in press)},
      title={SICNav-Diffusion: Safe and Interactive Crowd Navigation with Diffusion Trajectory Predictions},
      year={2025},
      volume={},
      number={},
      pages={},
      url={https://arxiv.org/abs/2503.08858}}
```
## Setup
In a conda environment with Python 3.8.13,

1. Install this package using pip:
    ```
    pip install -e .
    ```
2. Install the required libraries:
    ````
    pip install -r requirements.txt
    ````
3. Clone and install [Python-RVO2](https://github.com/sybrenstuvel/Python-RVO2) library. Note that a compatible version of Cython `0.29.33` will be installed already in step 2. You should only need to run:
    ```
    cd <path-to-Python-RVO2-dir>/Python-RVO2/
    python setup.py build
    python setup.py install
    pip install -e .
    ```

4. (Recommended) Install HSL to use advanced solvers in IPOPT, the settings that we use in `campc.py` make use of a linear solver from HSL, however the code in this repo will work with the default IPOPT settings as well. Instructions: https://github.com/casadi/casadi/wiki/Obtaining-HSL.

5. (**To use real-time solver**) The SICNav versions that run in real-time, including SICNav-Diffusion, use the [Acados](https://github.com/acados/acados) solver [v0.2.6](https://github.com/acados/acados/releases/tag/v0.2.6). Complete installation instructions can be found on the [Acados website](https://github.com/acados/acados). To clone the version that we use,
    ```
    cd <where-you-want-acados-source-code>
    git clone https://github.com/acados/acados.git
    cd acados
    git checkout 285d382 # to obtain v0.2.6
    git submodule update --recursive --init
    ```
    After cloning the source code, please follow the [build instructions](https://docs.acados.org/installation/index.html#build-and-install-acados). Note that the build options are system-dependent and can have a large impact on the performance of the solver. Our use requires `-DACADOS_PYTHON=ON`.

    Finally, please follow the linked instructions to install the [Acados Python Interface](https://docs.acados.org/python_interface/index.html) into your conda environment. First activate your conda environment then follow [steps 3 and 4](https://docs.acados.org/python_interface/index.html).


## Testing Crowd Navigation Algorithms

### SICNav (2024 T-RO)
The following algorithms can be visualized by running the following commands in the repo's root directory:
```
python simple_test.py --policy <policy> --env_config sicnav/config/env.config --policy_config sicnav/config/policy.config
```

- Collision Avoidance MPC (`--policy campc`) can be configured in `sicnav/configs/policy.config` to act as the following algorithms described in the T-RO paper:
    - **SICNav-p (ours)**: our algorithm with access to privileged information about the humans
    - **SICNav-np (ours)**: our algorithm without access to privileged information about the humans
    - **MPC-CVMM**: the MPC baseline that does not model human interactively

- Dynamic Window Approach (`--policy dwa`)

To train and visualize the Reinforcement Learning algorithms, **SARL** and **RGL**, please see the `RL_nav/` subdirectory.

### SICNav-Diffusion (2025 RA-L)

The following algorithms can be visualized by running the following commands in the repo's root directory:
```
python simple_test.py --policy sicnav_acados
```
- The implementation of SICNav with the real-time Acados solver `--policy sicnav_acados` can be configured in `sicnav_diffusion/configs/policy.config` to act as the following algorithms described in the RA-L paper:
    - **SICNav-iMID (ours)**: by setting `human_pred_MID = true` and `human_pred_MID_vanil_as_joint = true`
    - **SICNav-iMID (ours)**: by setting `human_pred_MID = true` and `human_pred_MID_vanil_as_joint = true`
    - **SICNav-CVG (ours)**: by setting `human_goal_cvmm = true`. This setting is equivalent to SICNav-np in the T-RO paper, however **using the faster Acados solver rather than Casadi's built-in IPOPT as in the `sicnav` folder**.

Details regarding the training of human prediction models iMID and JMID can be found in `sicnav_diffusion/JMID/MID/ReadMe.md`.
#### Important Notes

- If you would like to use SICNav on your robot in real time, you can set `outdoor_robot_setting = True` for a real-time configuration of the Acados optimization problem, then call the `select_action(...)` function to obtain solutions. (File: `sicnav_diffusion/policy/sicnav_acados.py`)
- We use JITted Casadi functions which results in a dump of temporary files in this folder. To clean up these temporary files, you can run the command `bash clean_temp_files.sh`.
- **Acados Cache**: Acados generates C code of the problem then uses Just-in-time compilation (JIT) to achieve faster performance. We store the generated and compiled code in the `acados_cache` folder, using a hash key generated from the `env.config` and `policy.config` contents. This way, if you change something in the code, please ensure to remove the `acados_cache` folder in order to remove the out-dated cached Acados code/binaries.

## Contributors

This repository is primarily developed by [Sepehr Samavi](github.com/sepsamavi) (`sicnav`, `sicnav_diffusion` and `crowd_sim_plus`), [James R. Han](github.com/james-r-han) (`RL_nav` and `crowd_sim_plus`), [Anthony Lem](github.com/anthonyjlem) (`JMID`) and Fumiaki Sato (`JMID`).
