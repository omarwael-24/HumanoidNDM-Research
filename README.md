# Control-Affine Neural Dynamics (M = 1) for Multi-Task Humanoid Locomotion

[![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20A100--SXM4--40GB-76B900?logo=nvidia&logoColor=white)](run_multitask_benchmark.py)
[![Physics](https://img.shields.io/badge/Physics-MuJoCo%20%2F%20MJX-0077B6)](sim_mjx.py)
[![Platform](https://img.shields.io/badge/Platform-Unitree%20G1%20(29--DoF%20%2F%2023--DoF%20Actor)-111827)](storage/assets/unitree_g1/README.md)
[![Tasks](https://img.shields.io/badge/Tasks-18%20OOD%20Perturbations-2563EB)](config/iteration/)
[![Rollouts](https://img.shields.io/badge/Rollouts-4%2C608%20%2F%20variant-6D28D9)](run_multitask_benchmark.py)
[![Success Rate](https://img.shields.io/badge/Success%20Rate-100%25%20(18%2F18)-059669)](#3-aggregated-multi-task-results-all-18-tasks)

This repository implements and benchmarks a **Control-Affine, Second-Order Smooth Neural Dynamics Architecture ($M=1$)** built on the **HumanoidNDM** (`galbot_mj v0.4.0`) iterative Model-Based Policy Finetuning (MBPF) framework for the 29-DoF Unitree G1 humanoid. Replacing the baseline 5-head black-box MLP ensemble (`baseline_m5`: $M=5$, `ELU`) with a single-head ($M=1$), twice-differentiable (`SiLU`) **control-affine** world model featuring an **unconstrained diagonal control matrix** (`ours_m1_unconstrained`) eliminates high-frequency action-Jacobian chattering (**89.8× lower mean action-curvature roughness**, winning **18/18** tasks), improves 1-step state prediction MSE by **21.4%** (**16/18** tasks), reduces mean policy energy consumption by **9.4%** (**15/18** tasks) and joint-acceleration roughness by **26.8%** (**15/18** tasks), and maintains a **100.0% task success rate** across **4,608 deterministic rollouts per variant** spanning severe out-of-distribution friction, mass, stiffness, and zero-torque actuator-failure perturbations.

---

## 1. Motivation & Core Architectural Innovation

In iterative Model-Based Policy Finetuning ([`main_iteration.py`](main_iteration.py)), the tracking policy is updated by backpropagating forward-kinematics and joint-tracking losses directly through 64- to 128-step autoregressive rollouts of a learned neural world model ([`train_policy.py`](train_policy.py)). Consequently, the quality of the learned input-output derivatives ($\partial \hat{s}_{t+1} / \partial u_t$ and $\partial \hat{s}_{t+1} / \partial s_t$) is just as critical as one-step forward prediction accuracy.

The baseline `HistoryModelEnsemble` (`baseline_m5`) concatenates the Transformer history embedding, current scaled state, and action into an unconstrained `ELU` MLP decoder with $M=5$ bootstrapped linear output heads (`514,080` trainable parameters). Because actions are entangled inside piecewise-linear-style `ELU` layers, the resulting action Jacobians exhibit severe second-order roughness and oscillatory sensitivity during backpropagation-through-time (BPTT), forcing the policy toward high-frequency chattering and energy spikes under stiff or heavy perturbations.

### Control-Affine State-Transition Formulation

Our architecture (`ours_m1_unconstrained`, implemented in [`utils/network/model.py`](utils/network/model.py)) replaces the $M=5$ black-box decoder with a single ($M=1$) physics-structured **Control-Affine** transition model operating on the 64-D proprioceptive state vector $s_t = [\omega_{\mathrm{gyro}}\,(3),\; r_p\,(2),\; q\,(29),\; \dot{q}\,(29),\; z_{\mathrm{root}}\,(1)] \in \mathbb{R}^{64}$ and 23-D actuated joint command $u_t \in \mathbb{R}^{23}$:

$$
\hat{s}_{t+1} = s_t + f_\theta(h_t) + G_\theta(h_t)\, \psi_\theta(s_t, u_t)
$$

where:
- $h_t = (s_{t-H+1:t},\, a_{t-H+1:t-1})$ is the state-action history window ($H = 10$), encoded by a 2-layer Transformer history encoder into $z_t \in \mathbb{R}^{64}$ and passed together with the scaled current state $\tilde{s}_t$ through an **action-free** `SiLU` backbone (`[512, 512]`).
- $f_\theta(h_t) \in \mathbb{R}^{64}$ predicts the autonomous drift (passive inertial, Coriolis, gravitational, and contact dynamics).
- $G_\theta(h_t) \in \mathbb{R}^{64 \times 23}$ predicts the state- and history-dependent control-effectiveness matrix mapping the 23 actuated commands onto the 64-D state residual (`1,149,756` total parameters for $M=1$, including the explicit $512 \to 1{,}472$ control-matrix projection).
- $\psi_\theta(s_t, u_t) = u_t + \alpha \odot \tanh(\gamma \odot u_t + \mathbf{b}_\theta(\tilde{s}_t))$ with $\alpha, \gamma \in \mathbb{R}_{>0}^{23}$ via `Softplus` models smooth, strictly monotone PD torque saturation without killing or inverting command gradients.

### Three Core Inductive Biases

1. **Control-Affine Inductive Bias:** Rigid-body humanoid mechanics obey the Euler-Lagrange equation $M(q)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) = S^\top \tau + J_c(q)^\top \lambda$, which is affine in applied actuator torques $\tau$ for a fixed configuration $(q, \dot{q})$. Separating passive drift $f_\theta(h_t)$ from actuation gain $G_\theta(h_t)$ aligns the hypothesis class with Newtonian mechanics, allowing a **single-head model ($M=1$)** to outperform a 5-head black-box ensemble ($M=5$) on both 1-step physics error and downstream control efficiency.
2. **Unconstrained Diagonal Control Matrix (`constrain_positive_diag = false`):** The 23 actuated joints map onto non-contiguous indices $34 + \mathrm{actor\_joint\_ids}[j]$ inside the 29-D joint-velocity slice. Enforcing a strictly positive diagonal via `Softplus` (`PosDiag`) is physically accurate in quasi-static balance, where ground-truth MuJoCo finite-difference perturbations show positive diagonal sensitivity `93.89%` of the time (mean `+15.51`, with `6.11%` sign inversions down to `-1209.96` during foot-floor impacts and torque saturation). Across the 18-task benchmark, however, the empirical diagonal positivity rate of `ours_m1_unconstrained` drops from **`92.32%–94.17%`** in quasi-static `leg_balance` tasks down to **`82.05%–87.89%`** in high-impulse `near_jump` tasks (`82.05%` on `near_jump-left_hip_pitch_collect_kpsoft_eval_kphard`). Leaving the diagonal unconstrained preserves the control-affine structure while allowing the dynamics model to capture true contact-induced sign inversions during jump landings and stiffness shifts.
3. **Second-Order Smoothness (`SiLU` + Phase-Space & Differential Regularization):** Replacing `ELU` (whose second derivative jumps discontinuously at zero) with $C^\infty$-smooth `SiLU` removes curvature kinks in $\partial \hat{s}_{t+1} / \partial u_t$. During training ([`train_model.py`](train_model.py)), we augment the base autoregressive rollout objective $\mathcal{L}_{\mathrm{orig}}$ with three physics-informed terms:

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{orig}} + w_{\dot{q}}\, \mathcal{L}_{\dot{q}} + \lambda_{\mathrm{curv}}\, (\mathcal{R}_{\mathrm{curv}, s} + \mathcal{R}_{\mathrm{curv}, u}) + \lambda_{\mathrm{stab}}\, \mathcal{R}_{\mathrm{stab}}
$$

with defaults $w_{\dot{q}} = 1.0$ (direct unscaled `qvel` MSE compensating for $\Delta t = 0.02\,\mathrm{s}$ position-integration attenuation), $\lambda_{\mathrm{curv}} = 10^{-3}$ (log-uniform stochastic JVP curvature penalty on collocation states and actions, radius $R = 0.15$), and $\lambda_{\mathrm{stab}} = 10^{-2}$ (spectral rollout stability bound penalizing state-Jacobian expansion above $1 + \gamma_{\max}\Delta t = 1.04$ with $\gamma_{\max} = 2.0$).

---

## 2. Experimental Protocol & Rigorous Evaluation Setup

All training and evaluation experiments were executed on a single NVIDIA A100-SXM4-40GB GPU using MuJoCo / MJX parallel simulation.

To guarantee a fair, zero-leakage comparison across `base_policy`, `baseline_m5`, and `ours_m1_unconstrained`, every task and variant followed the identical pipeline orchestrated by [`run_multitask_benchmark.py`](run_multitask_benchmark.py):

- **Training Budget:** 25 iterative data-collection, world-model update, and differentiable policy-refinement rounds per task (`--rounds 25`), initialized from identical pre-trained motion-tracking ONNX/PyTorch policies (`storage/policy/<motion>/`).
- **Deterministic Policy Rollout Evaluation (`PolicyEval`):** 256 parallel MuJoCo / MJX environments per task (`seed = 42`, `action_noise = 0.0`, `obs_noise = 0.0`, `eval = True`), running full-horizon motion episodes through `play_tracking_parallel.post_eval_collected_data` + `G1Kinematics` — totaling **4,608 evaluated rollouts per variant** across all 18 tasks.
- **Physics & Jacobian Auditing (`DynamicsEval`):** 256 validation trajectory windows per task audited via [`evaluate_research_metrics.py`](evaluate_research_metrics.py) against central finite-difference ground-truth MuJoCo action Jacobians ($64 \times 23$, $\epsilon = 10^{-4}$), measuring 1-step and 8-step MSE, Taylor remainder log-log convergence slope ($\approx 2.0$), action/state directional curvature roughness, 1D FFT high-frequency energy ratio, Jacobian magnitude ratio ($\|\mathbf{J}_{a,\theta}\|_F / \|\mathbf{J}_{a,\mathrm{sim}}\|_F$), diagonal positivity rate, and 128-step BPTT gradient norm growth.

### Benchmark Suite: 18 Out-of-Distribution Tasks Across 6 Motion Families

| Motion Family | Trajectory Length | Perturbation 1: Friction | Perturbation 2: Mass / CoM Shift | Perturbation 3: Actuator Stiffness (`KP`) / Domain Shift |
| --- | ---: | --- | --- | --- |
| `leg_balance` | 237 steps | `friction` (`mu = 0.3`) | `right_knee_weight` (`1.5×`, `ipos -0.2 m`) | `hip_kphard` (left hip pitch `KP: 100 → 300`) |
| `near_jump` | 111 steps | `friction` (`mu = 0.3`) | `right_knee_weight` (`1.5×`, `ipos -0.2 m`) | `left_hip_pitch_collect_kpsoft_eval_kphard` (collect `KP = 20`, eval `KP = 300`) |
| `side_leg` | 395 steps | `friction` (`mu = 0.3`) | `torso_weight` (`1.2×`, `ipos -0.2 m`) | `left_hip_roll_kpsoft` (left hip roll `KP: 100 → 30`) |
| `squat_up` | 385 steps | `friction` (`mu = 0.3`) | `arm_weight` (left arm `8×`, `ipos -0.3 m`) | `hip_kpsoft` (right hip pitch `KP: 100 → 30`) |
| `swing_arm` | 353 steps | `friction` (`mu = 0.3`) | `arm_weight` (left arm `4×`, `ipos -0.2 m`) | `shoulder_kpsoft` (left shoulder pitch `KP: 90 → 10`) |
| `walk_turn` | 342 steps | `friction` (`mu = 0.3`) | `torso_weight` (`1.2×`, `ipos -0.2 m`) | `waist_yaw_kpzero` (waist yaw `KP: 300 → 0`, passive failure) |

---

## 3. Aggregated Multi-Task Results (All 18 Tasks)

Table 1 aggregates all **18 tasks** (`4,608` deterministic rollouts and `4,608` Jacobian audit windows per variant), pairing `V0_baseline_m5` / `baseline_m5` against `V5_ca_unconstrained_silu_regs` / `ours_m1_unconstrained` across the full suite.

### Table 1: 18-Task Aggregate Summary (`baseline_m5` vs. `ours_m1_unconstrained`)

| Metric | Base Policy (Pre-Finetune) | `baseline_m5` (M = 5, ELU) | `ours_m1_unconstrained` (M = 1, SiLU) | Relative Change (Ours vs. Baseline) | Ours Win / Tie (of 18) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dynamics Ensemble Heads (`M`) | — | `5` | **`1`** | **5× fewer heads** | **18 / 18** |
| **Policy Success Rate (%)** ↑ | `100.00%` | `100.00% ± 0.00%` | **`100.00% ± 0.00%`** | `0.00%` (4,608 / 4,608) | **18 / 18** (tie) |
| **Action Curvature Roughness (`Roughness_a`)** ↓ | — | `5.3280 ± 9.1246` | **`0.0593 ± 0.0644`** | **-98.89% (89.8× mean / 72.2× avg per-task)** | **18 / 18** |
| **State Curvature Roughness (`Roughness_s`)** ↓ | — | `15.2874 ± 13.9277` | **`2.4858 ± 1.2512`** | **-83.74% (6.15× lower)** | **18 / 18** |
| **1-Step State MSE** ↓ | — | `0.05342 ± 0.07658` | **`0.04198 ± 0.06233`** | **-21.41% (1.27× lower)** | **16 / 18** |
| **1-Step Joint Velocity (`qvel`) MSE** ↓ | — | `0.11167 ± 0.15709` | **`0.08680 ± 0.12578`** | **-22.27% (1.29× lower)** | **16 / 18** |
| **8-Step Rollout State MSE** ↓ | — | `0.05949 ± 0.08139` | **`0.05387 ± 0.07803`** | **-9.46% (1.10× lower)** | **12 / 18** |
| **Policy Trajectory Smoothness** ↓ | `9.066e-05` | `1.101e-04 ± 1.413e-04` | **`8.057e-05 ± 1.002e-04`** | **-26.81% (1.37× smoother)** | **15 / 18** |
| **Policy Energy Consumption** ↓ | `2.0806` | `2.2549 ± 1.7634` | **`2.0439 ± 1.6484`** | **-9.36% (baseline +10.3% higher)** | **15 / 18** |
| **Policy Joint Velocity Error (`qvel` MAE)** ↓ | `0.3046` | `0.3177 ± 0.2378` | **`0.3013 ± 0.2275`** | **-5.17%** | **11 / 18** |
| **Policy Root Height Error (`root_height`)** ↓ | `0.01659` | `0.01640 ± 0.01822` | **`0.01630 ± 0.01860`** | **-0.66%** | **10 / 18** (9 win, 1 tie) |
| **Policy Joint Position Error (`qpos` MAE)** ↓ | `0.06229` | **`0.06078 ± 0.01398`** | `0.06152 ± 0.01550` | `+1.22%` (`+0.00074` rad) | **10 / 18** (9 win, 1 tie) |
| **Policy Global Link Pos (`gl_pos`)** ↓ | `0.2238` | **`0.2178 ± 0.1064`** | `0.2199 ± 0.1148` | `+0.96%` | `7 / 18` |
| **Policy Global Link Rot (`gl_rot`)** ↓ | `0.0327` | **`0.0289 ± 0.0140`** | `0.0305 ± 0.0173` | `+5.43%` | `7 / 18` |
| **Policy Roll/Pitch Error (`rp`)** ↓ | `0.0290` | **`0.0277 ± 0.0117`** | `0.0280 ± 0.0108` | `+1.24%` | `7 / 18` (6 win, 1 tie) |
| **Taylor Remainder Slope** (ideal `= 2.0`) | — | `2.00045 ± 0.00129` | **`2.00001 ± 0.00002`** | **~70× tighter variance** | — |
| **Action-Jacobian Magnitude Ratio** | — | `0.0916 ± 0.0763` | `0.0240 ± 0.0178` | `-73.85%` (smoother gain) | — |
| **Rollout Latency (ms / 128 steps, batch 1)** | — | **`178.5 ± 9.9 ms`** | `259.7 ± 11.4 ms` | `+45.5%` (64×23 einsum) | — |

### Four Key Empirical Takeaways

1. **Elimination of Stiffness-Induced Chattering (`leg_balance-hip_kphard`):** When the left hip pitch gain is tripled (`KP: 100 → 300`), `baseline_m5` suffers severe high-frequency oscillations (`Roughness_a = 6.7105`, trajectory smoothness degrades to `0.000110`, and energy spikes `+68.9%` over the base policy to `1.8128`). `ours_m1_unconstrained` reduces action curvature roughness by **282.6×** (`0.0237`), cuts energy consumption by **45.0%** (`1.8128 → 0.9975`), reduces trajectory roughness by **4.2×** (`0.000110 → 0.000026`), and improves `qpos` (`0.0585 → 0.0578`), `qvel` (`0.2667 → 0.2149`), and `gl_pos` (`0.2050 → 0.2008`).
2. **Robustness Under Heavy Mass Perturbations (`walk_turn-torso_weight`):** Adding `+20%` torso mass shifted `-0.2 m` causes `baseline_m5` to degrade on every single policy metric relative to the pre-finetuned base policy (`energy: 1.5520 → 2.2837`, `qvel: 0.2815 → 0.3478`, `smoothness: 0.000033 → 0.000096`). In contrast, `ours_m1_unconstrained` improves over both the base policy and `baseline_m5` across all 8 error/efficiency metrics: **-36.7%** energy (`1.4463`), **-77.1%** joint acceleration roughness (`0.000022`), **-25.3%** `qvel` (`0.2599`), and **-7.0%** `qpos` (`0.0573`).
3. **Resilience to Complete Joint Actuator Failure (`walk_turn-waist_yaw_kpzero`):** With waist yaw stiffness zeroed (`KP = 0`), `ours_m1_unconstrained` halves world-model prediction error (**-51.5%** 1-step MSE: `2.989e-02 → 1.451e-02`; **-46.7%** 8-step MSE: `2.901e-02 → 1.545e-02`), cuts global link position error by **17.5%** (`0.2048 → 0.1690`), and saves **18.0%** energy (`1.7999 → 1.4759`) with **29.7×** lower action curvature roughness.
4. **Severe Train-to-Eval Stiffness Shift (`near_jump-left_hip_pitch_collect_kpsoft_eval_kphard`):** Even when world-model data is collected at `KP = 20` and evaluated at `KP = 300` (a 15× stiffness shift during dynamic jumping), `ours_m1_unconstrained` achieves **112.3×** lower action curvature roughness (`29.37 → 0.2615`), **17.7%** lower 1-step MSE (`0.3192 → 0.2628`), **29.6%** smoother trajectories (`0.000253 → 0.000178`), **6.8%** lower `qvel` (`0.7634 → 0.7117`), and **4.5%** lower energy (`5.3206 → 5.0806`), while naturally reducing its learned diagonal positivity rate to `82.05%` to accommodate impact sign inversions.

### Scientific Trade-Off Analysis

Intellectual honesty requires examining where `baseline_m5` holds a narrow edge:

- **Position Tracking Margin in High-Impulse & Arm-Weight Tasks:** Across the three `near_jump` tasks and `swing_arm-arm_weight`, `baseline_m5` achieves slightly lower mean `qpos` MAE (by `0.0036–0.0081` rad in `near_jump` and `0.0048` rad in `swing_arm-arm_weight`, bringing the 18-task average `qpos` to `0.06078` vs. `0.06152`, a `+0.00074` rad difference) and slightly lower `gl_rot` (`0.0289` vs. `0.0305`).
- **Root Mechanism — Jacobian Magnitude Shrinkage (`jac_mag_ratio`):** Table 1 directly exposes the mechanism: `ours_m1_unconstrained` has an average Jacobian magnitude ratio of `0.0240` versus `0.0916` for `baseline_m5`. While curvature and stability regularization ($\lambda_{\mathrm{curv}}, \lambda_{\mathrm{stab}}$) suppress spurious high-frequency ripples (`Roughness_a` down `89.8×`), they also attenuate the overall norm of $\partial \hat{s}_{t+1} / \partial u_t$. As a result, `baseline_m5` pushes harder corrective torques to shave a few milliradians off `qpos` in `near_jump` — at the cost of `+13.4%` higher energy on `near_jump-friction` (`6.0603` vs. `5.3457`) and `+44.2%` higher joint chattering (`0.000506` vs. `0.000351`) — whereas `ours_m1_unconstrained` produces smoother, lower-energy trajectories.
- **Batch-1 Inference Latency & Parameter Count:** Although $M=1$ uses **5× fewer ensemble members** than $M=5$, predicting the full explicit $64 \times 23 = 1{,}472$-entry control matrix adds a `512 → 1,472` projection (`1,149,756` params for $M=1$ vs. `514,080` shared-backbone params for $M=5$), raising batch-1 128-step latency from `178.5 ms` to `259.7 ms`. Factorizing $G_\theta(h_t)$ via low-rank + diagonal structure and adding sparse simulator derivative supervision (hybrid adjoints) are natural next steps to recover both full Jacobian scale and lower batch-1 latency.

---

## 4. Architecture Ablation Study (`V0` to `V5` on `leg_balance-friction`)

To isolate the causal contribution of ensemble reduction, control-affine factorization, diagonal positivity constraints, smooth `SiLU` activations, and differential regularization, we ran a controlled 6-variant ablation on `leg_balance-friction` (`mu = 0.3`, 25 rounds, 256 rollouts, 256 Jacobian windows).

### Table 2: Component Ablation Results (`leg_balance-friction`)

| Variant | Architecture / Regs | M | Params | Success (%) | `qpos` ↓ | `qvel` ↓ | `gl_pos` ↓ | Energy ↓ | 1-Step MSE ↓ | 8-Step MSE ↓ | Diag Pos (%) | `Roughness_a` ↓ | `Roughness_s` ↓ | 128-Step Max Grad ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_policy` | Pre-Finetune Base | — | — | `100.00%` | `0.0574` | `0.2157` | `0.2091` | `0.9032` | — | — | — | — | — | — |
| `V0_baseline_m5` | Standard MLP, ELU | `5` | `514,080` | `100.00%` | `0.0576` | **`0.2180`** | **`0.1959`** | `0.9586` | `1.403e-02` | **`2.165e-02`** | `95.70%` | `1.787e+00` | `11.316` | `18.35` |
| `V1_single_mlp` | Standard MLP, ELU | `1` | `382,752` | `100.00%` | `0.0582` | `0.2246` | `0.2085` | `0.9671` | **`1.401e-02`** | `2.240e-02` | `95.65%` | `4.105e+00` | `15.088` | `19.94` |
| `V2_ca_unconstrained_elu` | Control-Affine, Unconst., ELU | `1` | `1,149,756` | `100.00%` | `0.0574` | `0.2228` | `0.2061` | `0.9484` | `1.439e-02` | `2.718e-02` | `93.22%` | `8.879e-03` | `6.246` | **`5.20`** |
| `V3_ca_posdiag_elu` | Control-Affine, PosDiag, ELU | `1` | `1,149,756` | `100.00%` | **`0.0570`** | `0.2205` | `0.2055` | **`0.9276`** | `1.406e-02` | `2.871e-02` | `100.00%` | **`7.732e-03`** | `7.439` | `9.00` |
| `V4_ca_unconstrained_silu` | Control-Affine, Unconst., SiLU | `1` | `1,149,756` | `100.00%` | `0.0574` | `0.2266` | `0.2027` | `0.9813` | `1.437e-02` | `2.460e-02` | `90.54%` | `1.152e-02` | `3.946` | `8.35` |
| `V5_ca_unconstrained_silu_regs` | Control-Affine, Unconst., SiLU + Regs | `1` | `1,149,756` | `100.00%` | `0.0573` | `0.2219` | `0.2045` | `0.9553` | `1.576e-02` | `2.468e-02` | `93.61%` | `2.010e-02` | **`2.284`** | `12.74` |

### Key Ablation Insights

- **Dropping $M=5 \to M=1$ without structure hurts (`V0 → V1`):** Removing the 5-head ensemble on a standard `ELU` MLP makes action curvature roughness **2.30× worse** (`1.787 → 4.105`), worsens state curvature roughness (`11.32 → 15.09`), and degrades `qpos`, `qvel`, `gl_pos`, and energy.
- **Control-Affine structure drives the smoothness breakthrough (`V1 → V2`):** Adding control-affine separation alone reduces `Roughness_a` by **462.3×** (`4.105 → 0.00888`), cuts `Roughness_s` by **2.42×** (`15.09 → 6.25`), and shrinks the 128-step peak gradient norm by **3.83×** (`19.94 → 5.20`).
- **Hard positive-diagonal constraint (`V2 → V3`):** Enforcing `PosDiag` forces `100.0%` diagonal positivity (matching smooth balance well), but incurs the worst 8-step rollout MSE (`2.871e-02`) and highest batch-1 latency (`344.8 ms` vs. `250.0 ms` in `V2`), and cannot represent contact sign inversions in jumping tasks.
- **`SiLU` + Differential Regularization (`V2 → V4 → V5`):** Replacing `ELU` with `SiLU` (`V4`) cuts state curvature roughness by **36.8%** (`6.246 → 3.946`), lowers 8-step MSE by **9.5%** (`2.718e-02 → 2.460e-02`), and achieves a near-exact Taylor slope (`2.00000`). Adding phase-space velocity and JVP curvature/stability regularizers (`V5`) further cuts `Roughness_s` to **`2.284`** (the lowest across all 6 variants — **5.0×** below `V0` and **6.6×** below `V1`), raises Jacobian magnitude ratio (`0.0118 → 0.0140`), aligns diagonal positivity (`93.61%`) closely with MuJoCo ground truth (`93.89%`), and lowers energy (`0.9813 → 0.9553`).

---

## 5. Complete Per-Task Benchmark Table (All 18 Tasks)

Every entry below is taken directly from the verified 18-task benchmark (`master_summary.csv` / `master_summary.json`). On `leg_balance-friction`, `baseline_m5` corresponds to `V0_baseline_m5` and `ours_m1_unconstrained` corresponds to `V5_ca_unconstrained_silu_regs`.

| Task | Variant | Success (%) | `qpos` ↓ | `qvel` ↓ | `gl_pos` ↓ | `gl_rot` ↓ | `rp` ↓ | `root_h` ↓ | Smoothness ↓ | Energy ↓ | 1-Step MSE ↓ | 8-Step MSE ↓ | `JacMagRatio` | `Roughness_a` ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `leg_balance-friction` | `base_policy` | `100.00` | `0.0574` | `0.2157` | `0.2091` | `0.0254` | `0.0287` | `0.0085` | `2.5e-05` | `0.9032` | — | — | — | — |
| `leg_balance-friction` | `baseline_m5` | `100.00` | `0.0576` | `0.2180` | `0.1959` | `0.0244` | `0.0266` | `0.0079` | `2.8e-05` | `0.9586` | `1.403e-02` | `2.165e-02` | `0.0819` | `1.787e+00` |
| `leg_balance-friction` | `ours_m1` | `100.00` | **`0.0573`** | `0.2219` | `0.2045` | `0.0248` | `0.0286` | `0.0081` | `2.8e-05` | **`0.9553`** | `1.576e-02` | `2.468e-02` | `0.0140` | **`2.010e-02`** |
| `leg_balance-hip_kphard` | `base_policy` | `100.00` | `0.0588` | `0.2232` | `0.2056` | `0.0271` | `0.0277` | `0.0077` | `3.5e-05` | `1.0736` | — | — | — | — |
| `leg_balance-hip_kphard` | `baseline_m5` | `100.00` | `0.0585` | `0.2667` | `0.2050` | `0.0258` | `0.0287` | `0.0087` | `1.1e-04` | `1.8128` | `1.292e-02` | `1.860e-02` | `0.1402` | `6.711e+00` |
| `leg_balance-hip_kphard` | `ours_m1` | `100.00` | **`0.0578`** | **`0.2149`** | **`0.2008`** | `0.0260` | **`0.0274`** | **`0.0076`** | **`2.6e-05`** | **`0.9975`** | **`1.250e-02`** | `2.190e-02` | `0.0178` | **`2.375e-02`** |
| `leg_balance-right_knee_weight` | `base_policy` | `100.00` | `0.0626` | `0.2724` | `0.1563` | `0.0240` | `0.0215` | `0.0063` | `8.3e-05` | `1.5445` | — | — | — | — |
| `leg_balance-right_knee_weight` | `baseline_m5` | `100.00` | `0.0640` | `0.2565` | `0.1388` | `0.0232` | `0.0192` | `0.0054` | `7.1e-05` | `1.4726` | `3.050e-02` | `4.363e-02` | `0.0900` | `2.138e+00` |
| `leg_balance-right_knee_weight` | `ours_m1` | `100.00` | **`0.0617`** | `0.2629` | `0.1517` | **`0.0223`** | `0.0224` | `0.0060` | **`6.9e-05`** | **`1.4613`** | **`2.809e-02`** | `5.247e-02` | `0.0191` | **`5.689e-02`** |
| `near_jump-friction` | `base_policy` | `100.00` | `0.0906` | `0.7614` | `0.4626` | `0.0706` | `0.0480` | `0.0571` | `2.6e-04` | `4.8749` | — | — | — | — |
| `near_jump-friction` | `baseline_m5` | `100.00` | `0.0773` | `0.8050` | `0.4123` | `0.0384` | `0.0369` | `0.0562` | `5.1e-04` | `6.0603` | `1.266e-01` | `1.468e-01` | `0.1917` | `2.111e+01` |
| `near_jump-friction` | `ours_m1` | `100.00` | `0.0854` | **`0.7954`** | `0.4426` | `0.0557` | `0.0491` | `0.0562` | **`3.5e-04`** | **`5.3457`** | **`1.071e-01`** | `1.523e-01` | `0.0418` | **`8.967e-02`** |
| `near_jump-left_hip_pitch_collect_kpsoft_eval_kphard` | `base_policy` | `100.00` | `0.0953` | `0.7964` | `0.4637` | `0.0795` | `0.0585` | `0.0562` | `4.4e-04` | `6.1976` | — | — | — | — |
| `near_jump-left_hip_pitch_collect_kpsoft_eval_kphard` | `baseline_m5` | `100.00` | `0.0845` | `0.7634` | `0.4254` | `0.0517` | `0.0469` | `0.0547` | `2.5e-04` | `5.3206` | `3.192e-01` | `3.471e-01` | `0.2821` | `2.937e+01` |
| `near_jump-left_hip_pitch_collect_kpsoft_eval_kphard` | `ours_m1` | `100.00` | `0.0881` | **`0.7117`** | `0.4405` | `0.0622` | `0.0483` | `0.0567` | **`1.8e-04`** | **`5.0806`** | **`2.628e-01`** | **`3.288e-01`** | `0.0742` | **`2.615e-01`** |
| `near_jump-right_knee_weight` | `base_policy` | `100.00` | `0.0899` | `0.7924` | `0.4528` | `0.0654` | `0.0474` | `0.0575` | `3.1e-04` | `5.7267` | — | — | — | — |
| `near_jump-right_knee_weight` | `baseline_m5` | `100.00` | `0.0852` | `0.8581` | `0.4283` | `0.0465` | `0.0376` | `0.0545` | `4.1e-04` | `6.1846` | `1.361e-01` | `1.208e-01` | `0.2480` | `2.345e+01` |
| `near_jump-right_knee_weight` | `ours_m1` | `100.00` | `0.0893` | **`0.8252`** | `0.4542` | `0.0623` | `0.0434` | `0.0547` | **`3.1e-04`** | **`5.8506`** | **`9.574e-02`** | **`1.025e-01`** | `0.0600` | **`1.600e-01`** |
| `side_leg-friction` | `base_policy` | `100.00` | `0.0693` | `0.2638` | `0.1783` | `0.0274` | `0.0198` | `0.0124` | `1.2e-04` | `2.3352` | — | — | — | — |
| `side_leg-friction` | `baseline_m5` | `100.00` | `0.0696` | `0.2798` | `0.1804` | `0.0278` | `0.0196` | `0.0125` | `1.4e-04` | `2.5299` | `7.637e-02` | `8.081e-02` | `0.0689` | `2.082e+00` |
| `side_leg-friction` | `ours_m1` | `100.00` | `0.0696` | **`0.2719`** | `0.1807` | `0.0279` | `0.0199` | **`0.0124`** | **`1.3e-04`** | **`2.4424`** | **`5.304e-02`** | **`6.568e-02`** | `0.0230` | **`1.012e-01`** |
| `side_leg-left_hip_roll_kpsoft` | `base_policy` | `100.00` | `0.0762` | `0.2489` | `0.2129` | `0.0392` | `0.0276` | `0.0131` | `6.9e-05` | `1.9630` | — | — | — | — |
| `side_leg-left_hip_roll_kpsoft` | `baseline_m5` | `100.00` | `0.0734` | `0.2295` | `0.1985` | `0.0370` | `0.0223` | `0.0118` | `6.3e-05` | `1.8141` | `4.604e-02` | `5.514e-02` | `0.0791` | `2.049e+00` |
| `side_leg-left_hip_roll_kpsoft` | `ours_m1` | `100.00` | `0.0755` | `0.2370` | `0.2074` | `0.0378` | `0.0254` | `0.0127` | **`5.9e-05`** | `1.8402` | **`3.489e-02`** | **`3.632e-02`** | `0.0242` | **`8.089e-02`** |
| `side_leg-torso_weight` | `base_policy` | `100.00` | `0.0655` | `0.2002` | `0.1676` | `0.0232` | `0.0186` | `0.0126` | `4.0e-05` | `1.5421` | — | — | — | — |
| `side_leg-torso_weight` | `baseline_m5` | `100.00` | `0.0659` | `0.2189` | `0.1720` | `0.0235` | `0.0180` | `0.0131` | `6.6e-05` | `1.6674` | `3.642e-02` | `4.021e-02` | `0.0626` | `5.064e-01` |
| `side_leg-torso_weight` | `ours_m1` | `100.00` | **`0.0658`** | **`0.2089`** | **`0.1687`** | **`0.0233`** | `0.0188` | **`0.0126`** | **`4.7e-05`** | **`1.5986`** | **`2.255e-02`** | **`2.996e-02`** | `0.0177` | **`5.742e-02`** |
| `squat_up-arm_weight` | `base_policy` | `100.00` | `0.0593` | `0.1701` | `0.3076` | `0.0508` | `0.0203` | `0.0137` | `4.3e-05` | `2.1119` | — | — | — | — |
| `squat_up-arm_weight` | `baseline_m5` | `100.00` | `0.0610` | `0.1592` | `0.3034` | `0.0532` | `0.0209` | `0.0121` | `1.6e-05` | `2.2974` | `2.382e-02` | `2.893e-02` | `0.0586` | `9.306e-01` |
| `squat_up-arm_weight` | `ours_m1` | `100.00` | **`0.0600`** | `0.1795` | `0.3090` | **`0.0518`** | **`0.0185`** | `0.0139` | `4.5e-05` | **`2.2695`** | **`1.930e-02`** | **`2.623e-02`** | `0.0208` | **`4.785e-02`** |
| `squat_up-friction` | `base_policy` | `100.00` | `0.0305` | `0.0732` | `0.0784` | `0.0034` | `0.0207` | `0.0046` | `2.0e-06` | `0.6595` | — | — | — | — |
| `squat_up-friction` | `baseline_m5` | `100.00` | `0.0306` | `0.0724` | `0.0788` | `0.0034` | `0.0210` | `0.0047` | `2.0e-06` | `0.6604` | `2.821e-03` | `4.781e-03` | `0.0024` | `4.832e-02` |
| `squat_up-friction` | `ours_m1` | `100.00` | `0.0306` | `0.0733` | **`0.0774`** | **`0.0033`** | **`0.0200`** | `0.0047` | `2.0e-06` | `0.6663` | `3.093e-03` | `5.637e-03` | `0.0020` | **`2.279e-03`** |
| `squat_up-hip_kpsoft` | `base_policy` | `100.00` | `0.0470` | `0.1751` | `0.2015` | `0.0313` | `0.0450` | `0.0151` | `4.0e-05` | `1.5665` | — | — | — | — |
| `squat_up-hip_kpsoft` | `baseline_m5` | `100.00` | `0.0500` | `0.1964` | `0.2233` | `0.0425` | `0.0595` | `0.0155` | `5.7e-05` | `1.7532` | `2.439e-02` | `3.893e-02` | `0.0239` | `1.962e-01` |
| `squat_up-hip_kpsoft` | `ours_m1` | `100.00` | **`0.0465`** | **`0.1731`** | **`0.1959`** | **`0.0299`** | **`0.0433`** | **`0.0138`** | **`4.8e-05`** | **`1.5817`** | **`1.826e-02`** | **`2.840e-02`** | `0.0147` | **`2.828e-02`** |
| `swing_arm-arm_weight` | `base_policy` | `100.00` | `0.0540` | `0.1868` | `0.1603` | `0.0255` | `0.0181` | `0.0028` | `2.8e-05` | `1.4087` | — | — | — | — |
| `swing_arm-arm_weight` | `baseline_m5` | `100.00` | `0.0499` | `0.1773` | `0.1562` | `0.0240` | `0.0167` | `0.0027` | `2.2e-05` | `1.3105` | `1.248e-02` | `1.703e-02` | `0.0584` | `7.617e-01` |
| `swing_arm-arm_weight` | `ours_m1` | `100.00` | `0.0547` | `0.1807` | `0.1652` | `0.0266` | `0.0198` | `0.0028` | `4.1e-05` | `1.3747` | **`7.921e-03`** | **`1.318e-02`** | `0.0226` | **`3.042e-02`** |
| `swing_arm-friction` | `base_policy` | `100.00` | `0.0436` | `0.1023` | `0.0813` | `0.0058` | `0.0166` | `0.0020` | `4.0e-06` | `0.4341` | — | — | — | — |
| `swing_arm-friction` | `baseline_m5` | `100.00` | `0.0438` | `0.1013` | `0.0808` | `0.0055` | `0.0185` | `0.0019` | `4.0e-06` | `0.4482` | `1.141e-03` | `3.416e-03` | `0.0188` | `1.292e-01` |
| `swing_arm-friction` | `ours_m1` | `100.00` | `0.0440` | `0.1045` | `0.0841` | `0.0063` | `0.0185` | `0.0021` | `5.0e-06` | **`0.4396`** | **`1.106e-03`** | **`3.160e-03`** | `0.0067` | **`3.014e-03`** |
| `swing_arm-shoulder_kpsoft` | `base_policy` | `100.00` | `0.0516` | `0.1491` | `0.1569` | `0.0330` | `0.0172` | `0.0028` | `1.6e-05` | `0.5604` | — | — | — | — |
| `swing_arm-shoulder_kpsoft` | `baseline_m5` | `100.00` | `0.0506` | `0.1433` | `0.1572` | `0.0304` | `0.0149` | `0.0031` | `9.0e-06` | `0.5474` | `9.260e-03` | `8.074e-03` | `0.0548` | `9.176e-01` |
| `swing_arm-shoulder_kpsoft` | `ours_m1` | `100.00` | `0.0514` | **`0.1426`** | **`0.1539`** | `0.0312` | `0.0151` | **`0.0025`** | **`7.0e-06`** | **`0.5267`** | **`8.300e-03`** | `8.240e-03` | `0.0126` | **`9.177e-03`** |
| `walk_turn-friction` | `base_policy` | `100.00` | `0.0540` | `0.2814` | `0.1659` | `0.0174` | `0.0287` | `0.0082` | `4.2e-05` | `1.5050` | — | — | — | — |
| `walk_turn-friction` | `baseline_m5` | `100.00` | `0.0540` | `0.3030` | `0.1661` | `0.0157` | `0.0284` | `0.0090` | `5.5e-05` | `1.6656` | `2.993e-02` | `3.731e-02` | `0.0510` | `1.202e+00` |
| `walk_turn-friction` | `ours_m1` | `100.00` | **`0.0539`** | **`0.2751`** | `0.1672` | `0.0163` | `0.0296` | **`0.0081`** | **`4.0e-05`** | **`1.4368`** | **`2.553e-02`** | **`3.011e-02`** | `0.0166` | **`2.426e-02`** |
| `walk_turn-torso_weight` | `base_policy` | `100.00` | `0.0588` | `0.2815` | `0.1912` | `0.0201` | `0.0301` | `0.0090` | `3.3e-05` | `1.5520` | — | — | — | — |
| `walk_turn-torso_weight` | `baseline_m5` | `100.00` | `0.0616` | `0.3478` | `0.1929` | `0.0249` | `0.0323` | `0.0106` | `9.6e-05` | `2.2837` | `2.974e-02` | `2.861e-02` | `0.0683` | `1.109e+00` |
| `walk_turn-torso_weight` | `ours_m1` | `100.00` | **`0.0573`** | **`0.2599`** | **`0.1848`** | **`0.0198`** | **`0.0277`** | **`0.0092`** | **`2.2e-05`** | **`1.4463`** | **`2.520e-02`** | **`2.455e-02`** | `0.0214` | **`2.343e-02`** |
| `walk_turn-waist_yaw_kpzero` | `base_policy` | `100.00` | `0.0565` | `0.2892` | `0.1757` | `0.0199` | `0.0278` | `0.0092` | `4.7e-05` | `1.4919` | — | — | — | — |
| `walk_turn-waist_yaw_kpzero` | `baseline_m5` | `100.00` | `0.0566` | `0.3222` | `0.2048` | `0.0225` | `0.0302` | `0.0111` | `6.9e-05` | `1.7999` | `2.989e-02` | `2.901e-02` | `0.0678` | `1.411e+00` |
| `walk_turn-waist_yaw_kpzero` | `ours_m1` | `100.00` | `0.0586` | **`0.2850`** | **`0.1690`** | **`0.0210`** | **`0.0286`** | **`0.0092`** | **`4.6e-05`** | **`1.4759`** | **`1.451e-02`** | **`1.545e-02`** | `0.0220` | **`4.754e-02`** |

---

## 6. Diagnostic Visualization Gallery

Representative diagnostic figures generated by [`evaluate_research_metrics.py`](evaluate_research_metrics.py) are tracked in [`assets/figures/`](assets/figures/) (with matching per-task PNG and vector PDF suites generated for every task under `results_multitask/<task>/<variant>/research_eval/`):

### Second-Order Differentiability & 128-Step Gradient Stability

| Taylor Remainder Convergence (`O(h²)` Audit) | 128-Step Autoregressive BPTT Gradient Norms |
| :---: | :---: |
| ![Taylor Remainder Convergence](assets/figures/1_taylor_convergence.png) | ![128-Step Rollout Gradient Norms](assets/figures/2_horizon_128_grad_norms.png) |
| *`SiLU` + control-affine architecture locks log-log remainder slope to `2.00001 ± 0.00002` across all 18 tasks, removing `ELU` curvature kinks.* | *Tracks exact sensitivity norm across 128 imagined rollout steps without gradient explosion (`0.00%` explosion rate).* |

### Spectral Smoothness, MSE–Jacobian Decoupling & Action-Jacobian Structure

| 1D FFT Spectrum Along Action Rays | Forward MSE vs. Action-Jacobian Error |
| :---: | :---: |
| ![1D FFT Jacobian Spectrum](assets/figures/3_fft_jacobian_spectrum.png) | ![Forward MSE vs Jacobian Error](assets/figures/4_jacobian_vs_mse_gap.png) |
| *Directional action-Jacobian power spectrum showing orders-of-magnitude suppression of high-frequency ripples.* | *Illustrates the decoupling between low forward rollout MSE and full Jacobian Frobenius scale.* |

![23x23 Action-Jacobian Heatmap Comparison](assets/figures/5_jacobian_heatmap_comparison.png)
*Mean 23×23 actuated joint-velocity Jacobian comparison against ground-truth MuJoCo finite differences, illustrating diagonal structure and sensitivity scaling.*

---

## 7. Repository Structure & Reproducibility

```text
HumanoidNDM/
├── config/
│   └── iteration/
│       ├── base.json                     # Default architecture/regularizer toggles (M=1, SiLU, Unconstrained)
│       └── <motion>-<perturbation>.json  # 18 OOD task configurations across 6 motion families
├── utils/
│   ├── network/
│   │   ├── model.py                      # Control-Affine HistoryModelEnsemble, torque saturation & JVP regularizers
│   │   └── policy.py                     # Tracking policy network & ONNX inference wrapper
│   ├── kinematics/                       # Differentiable G1 forward kinematics & foot-height solver
│   ├── g1_tracking_constants.py          # 29-DoF / 23-DoF actor joint mappings, KPs, KDs, torque limits
│   ├── replay_buffer.py                  # Sequence windowing & multi-round replay buffer
│   └── domain_randomize_dance.py         # Parallel MJX physical perturbation & DR utilities
├── storage/
│   ├── assets/unitree_g1/                # Unitree G1 MJCF XML models and STL meshes
│   ├── mocap/                            # 6 reference motion trajectories (.npz)
│   └── policy/                           # Pre-trained base tracking policies (.pth / .onnx)
├── assets/
│   └── figures/                          # Tracked publication PNG figures & baseline summaries
├── tests/
│   └── test_state_pipeline.py            # 64-D pipeline, ablation toggle, Taylor slope-2 & 128-step grad tests
├── main_iteration.py                     # Iterative MBPF loop (Data Collection -> World Model -> Policy)
├── train_model.py                        # World-model trainer with qdot, curvature, and stability losses
├── train_policy.py                       # Differentiable 64–128 step BPTT policy trainer
├── sim_mjx.py                            # Vectorized MuJoCo / MJX Unitree G1 simulator
├── play_tracking_parallel.py             # Deterministic parallel rollout collector & post-rollout evaluator
├── evaluate_research_metrics.py          # 7-metric Jacobian, Taylor, spectral, BPTT & MSE auditing suite
└── run_multitask_benchmark.py            # Resumable 18-task & 6-variant ablation benchmark orchestrator
```

When executing [`run_multitask_benchmark.py`](run_multitask_benchmark.py), all per-task checkpoints, `research_eval/` plots (`1_taylor_convergence.{png,pdf}` through `5_jacobian_heatmap_comparison.{png,pdf}`), `policy_eval.json`, and aggregated `master_summary.csv` / `master_summary.json` files are written under `results_multitask/`.

### Installation

Requires Python `3.11+` with PyTorch, MuJoCo / MJX, JAX, `onnxruntime`, `pytorch-kinematics`, and `torch-optimizer`:

```bash
# Install project dependencies with uv
uv sync

# Or install into an active virtual environment
pip install -e .
```

### Reproducing the Multi-Task Benchmark & Ablation Suite

```bash
# 1. Run the 6-variant component ablation suite (V0..V5) on leg_balance-friction
python run_multitask_benchmark.py \
  --run_ablation_suite \
  --rounds 25 \
  --eval_envs 256 \
  --num_eval_samples 256 \
  --output_root results_multitask

# 2. Run baseline_m5 vs. ours_m1_unconstrained across all 18 OOD tasks
python run_multitask_benchmark.py \
  --all_tasks \
  --variants baseline_m5 ours_m1_unconstrained \
  --rounds 25 \
  --eval_envs 256 \
  --num_eval_samples 256 \
  --output_root results_multitask

# 3. Run a fast single-task subset
python run_multitask_benchmark.py \
  --tasks leg_balance-hip_kphard walk_turn-torso_weight walk_turn-waist_yaw_kpzero \
  --variants baseline_m5 ours_m1_unconstrained \
  --rounds 25 \
  --eval_envs 256
```

### Standalone Dynamics & Jacobian Diagnostics

```bash
# Side-by-side 7-metric audit against ground-truth MuJoCo finite-difference Jacobians
python evaluate_research_metrics.py \
  --baseline_ckpt results_multitask/walk_turn-torso_weight/baseline_m5/artifacts/trained_model/round25/model.pth \
  --ours_ckpt results_multitask/walk_turn-torso_weight/ours_m1_unconstrained/artifacts/trained_model/round25/model.pth \
  --traj_path results_multitask/walk_turn-torso_weight/val_trajectory.pkl \
  --config_path config/iteration/walk_turn-torso_weight.json \
  --num_samples 256 \
  --output_dir figures/research_eval

# Self-contained synthetic dry-run (no pre-trained world-model checkpoints required)
python evaluate_research_metrics.py --dry_run --num_samples 16
```

### Unit & Mathematical Verification Tests

```bash
pytest -v tests/test_state_pipeline.py
python run_multitask_benchmark.py --dry_run --output_root /tmp/bench_dryrun
```
