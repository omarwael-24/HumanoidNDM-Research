# Physics-Structured Control-Affine Neural Dynamics for HumanoidNDM

[![Python](https://img.shields.io/badge/Python-3.11%20--%203.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![MuJoCo](https://img.shields.io/badge/MuJoCo%20%2F%20MJX-3.3.1-0077B6)](pyproject.toml)
[![Robot](https://img.shields.io/badge/Platform-Unitree%20G1%20(29--DoF%20%2F%2023--DoF%20Actor)-111827)](storage/assets/unitree_g1/README.md)
[![Task](https://img.shields.io/badge/Benchmark-leg__balance--friction%20(mu%3D0.3)-059669)](config/iteration/leg_balance-friction.json)

This repository is a research extension of **HumanoidNDM** (`galbot_mj v0.4.0`), an iterative Model-Based Policy Finetuning (MBPF) codebase for adapting Unitree G1 motion-tracking policies to perturbed physics.

The goal of this work was to investigate why policy finetuning through learned neural world models struggles with noisy or poorly conditioned gradients, and to test whether a single physics-structured, smooth dynamics model (`M=1`, SiLU) can match or improve on the default 5-model black-box ensemble (`M=5`, ELU) on the low-friction single-leg balance task (`leg_balance-friction`, mu = 0.3).

---

## 1. Background and the Problem We Started From

In the base HumanoidNDM loop (`main_iteration.py`), policy adaptation runs in three repeating steps:

1. Roll out the current ONNX policy in MuJoCo/MJX under the target dynamics (for example, a slippery floor with friction mu = 0.3) and save the transitions.
2. Train or finetune a neural world model (`HistoryModelEnsemble`) on a sliding replay buffer of collected rollouts.
3. Freeze the world model and update the tracking policy by backpropagating forward-kinematics and joint tracking losses through 64- to 128-step imagined rollouts.

Because step 3 differentiates directly through the learned dynamics over long horizons, the world model's Jacobian with respect to states and actions matters just as much as its forward prediction error. In the original codebase, the world model uses an ensemble of `M=5` bootstrapped heads on top of a black-box MLP decoder with `ELU` activations that takes `[history_embedding, current_state, action]` concatenated together.

That setup runs into what we call the **Gradient Reliability Gap**. A black-box MLP can achieve reasonable forward state MSE while still having rough, oscillatory derivatives with respect to actions, second-derivative kinks from `ELU`, and poorly behaved sensitivity norms over 128-step rollouts. Ensembling 5 bootstrapped models helps average out some of that noise, but it also multiplies the model count and does not fix the underlying smoothness of the decoder.

---

## 2. What We Changed in the Code and Why

All changes were kept inside [`utils/network/model.py`](utils/network/model.py), [`train_model.py`](train_model.py), and [`config/iteration/base.json`](config/iteration/base.json), with unit and mathematical checks added to [`tests/test_state_pipeline.py`](tests/test_state_pipeline.py). The external interfaces of `HistoryModelEnsemble` (`forward`, `forward_members`, `loss`, `loss_members`) were left unchanged so [`train_policy.py`](train_policy.py) and [`main_iteration.py`](main_iteration.py) work without modification.

### Control-affine decoder with positive-diagonal actuation

The world model operates on a 64-D proprioceptive state vector:

- `gyro` (`[0:3]`, scale 0.1)
- `rp` (`[3:5]`, root roll/pitch, scale 1.0)
- `qpos` (`[5:34]`, 29 joint position offsets from default pose, scale 1.0)
- `qvel` (`[34:63]`, 29 instantaneous joint velocities, scale 0.5)
- `root_height` (`[63:64]`, pelvis z-height, scale 1.0)

Notice that the state contains 29 joints, whereas the Unitree G1 actor controls 23 actuated joints (`actor_joint_ids`, skipping waist roll/pitch and wrist pitch/yaw). Any structural constraint on the actuated joint velocities therefore has to target the exact indices `34 + actor_joint_ids[j]` for `j = 0..22`, not a contiguous slice.

Instead of feeding the action `a_t` into the deep decoder MLP, we first pass only the Transformer history context `z_t` and the scaled current state `s_tilde_t` through an action-free backbone to obtain a hidden representation `h_t`. From `h_t`, we predict an unforced drift vector and a control-effectiveness matrix:

$$
\Delta \tilde{s}_{t+1} = f_{\text{drift}}(h_t) + B_\theta(h_t) \, \psi_\theta(\tilde{s}_t, a_t)
$$

This mirrors the control-affine structure of rigid-body dynamics (`M(q)^-1 tau`) and separates state-dependent inertia/contact geometry from the immediate action input.

To model PD torque saturation without letting action gradients vanish or flip sign, we pass `a_t` through an elementwise monotone saturation layer conditioned on the current state:

$$
\psi_\theta(\tilde{s}_t, a_t) = a_t + \alpha \odot \tanh(\gamma \odot a_t + b_\theta(\tilde{s}_t))
$$

Here `alpha = Softplus(raw_alpha) > 0` (initialized near 0.2) and `gamma = Softplus(raw_gamma) > 0` (initialized near 1.0). Because both are strictly positive, the derivative `d(psi_j)/d(a_j)` is always at least 1.0.

To build `B_theta(h_t)` (shape `64 x 23`), we predict a full coupling matrix (scaled by 0.1 at initialization for residual stability), mask out its 23 diagonal actuated-velocity entries `(34 + actor_joint_ids[j], j)`, and place a strictly positive learned diagonal gain on those exact entries:

$$
B_{\theta, \, 34 + \text{actor\_joint\_ids}[j], \, j}(h_t) = \text{Softplus}(d_{\theta, j}(h_t)) + \mu_{\min}, \quad \mu_{\min} = 10^{-2}
$$

Because `h_t` does not depend on `a_t` and `psi` is elementwise with slope >= 1, the model's own diagonal velocity Jacobian `d(qdot_next)/d(a)` is strictly positive everywhere by construction. We also initialize the drift, torque-bias, and diagonal-gain heads at a small residual scale so 128-step rollouts start close to identity rather than blowing up on step 1.

### Smooth activations (`SiLU` instead of `ELU`)

We replaced every `nn.ELU()` layer in the decoder with `nn.SiLU()` (the Transformer history encoder already uses `GELU` with `dropout = 0.0`). `ELU` is only continuously differentiable once (`C^1`) because its second derivative jumps at zero. Switching to `SiLU` makes the entire transition function infinitely differentiable (`C-infinity`), which removes local curvature kinks during second-order regularization and long-horizon backpropagation.

### Training losses and moving from `M=5` to `M=1`

In [`train_model.py`](train_model.py) and [`config/iteration/base.json`](config/iteration/base.json), we set `ensemble_num = 1` by default and added three terms to the original world-model loss `L_orig`:

$$
L_{\text{total}} = L_{\text{orig}} + w_{\dot{q}} L_{\dot{q}} + \lambda_{\text{curv}} (R_{\text{curv}} + R_{\text{act-curv}}) + \lambda_{\text{stab}} R_{\text{stab}}
$$

- **Direct phase-space velocity loss (`w_qdot = 1.0`):** Unscaled MSE on predicted 29-D joint velocities `qvel` against ground truth. Position-only supervision attenuates velocity gradients by `dt = 0.02 s` (50x), so supervising `qvel` directly helps the dynamics model lock onto joint velocities.
- **Stochastic log-uniform JVP curvature regularization (`lambda_curv = 1e-3`, `collocation_radius = 0.15`):** Around perturbed collocation states and actions, we sample Rademacher probes `v_s`, `v_a` and log-uniform finite-difference steps `delta` in `[1e-2, 1e-1]`, then penalize `(1/delta^2) || J(x + delta*v)v - J(x)v ||^2` using `torch.func.vmap` and `torch.func.jvp` for both state and action Jacobians. Log-uniform step sizes avoid aliasing zeros while staying well above float32 roundoff noise.
- **Spectral rollout stability regularization (`lambda_stab = 1e-2`, `gamma_max = 2.0`):** Reuses the state JVP `J_s v_s` and penalizes expansion beyond the continuous-time physical bound `(1 + gamma_max * dt) * ||v_s|| = 1.04 * ||v_s||` so sensitivities do not grow exponentially over 128-step policy rollouts.

---

## 3. Checking the Physics Assumption in MuJoCo (Chao's Perturbation Test)

Before trusting the positive-diagonal constraint, Dr. Chao Chen suggested checking a basic physical question: in MuJoCo itself, is the true diagonal entry `d(qdot_{t+1,i}) / d(a_{t,i})` always positive?

To measure this directly, we computed central finite-difference Jacobians (step size `eps = 10^-4`) in 1-env CPU MuJoCo on `leg_balance-friction` (mu = 0.3) across 256 validation states and all 23 actuated joints, giving 5,888 diagonal samples in total.

### Table 1: Ground-Truth MuJoCo Diagonal Positivity Test (256 states x 23 joints)

| Ground-Truth MuJoCo Diagnostic | Value |
| --- | ---: |
| Total Diagonal Perturbations Evaluated | `5,888` (`256 x 23`) |
| Overall Positive Diagonal Rate (`d(qdot_{t+1,i}) / d(a_{t,i}) > 0`) | **`93.89%`** |
| Sign-Inverted Entries (Contact Impacts / Torque Saturation) | `6.11%` |
| Per-Joint Positivity Rate (Min / Max across 23 Actuated Joints) | `63.67%` / `99.22%` |
| Actuated Joints with `< 100%` Positivity | `23 / 23` |
| Mean Diagonal Sensitivity (`d(qdot_{t+1,i}) / d(a_{t,i})`) | `+15.5123` |
| Minimum Observed Diagonal Sensitivity (Impact Spike) | `-1209.9575` |

The result is informative in both directions. Almost 94% of the time, pushing an action target positive really does push that joint's next-step velocity positive, with an average sensitivity of `+15.5123`. In the remaining `6.11%` of samples, however, the true simulator does flip sign (occasionally with large spikes down to `-1209.9575`), and every single one of the 23 joints flips sign at least once (the lowest joint is positive `63.67%` of the time).

Those sign inversions happen when a tiny action perturbation triggers a discontinuous foot-floor contact impact, slip transition, or torque-limit clamp within the 10 physics substeps. In other words, positive-diagonal actuation is a clean prior for the smooth ~94% operating regime (and keeps policy gradients from getting derailed by impact spikes), but it is an approximation, not an exact law during hard contact switches.

---

## 4. World-Model & Policy Rollout Benchmarks

We trained two models for 25 rounds on `config/iteration/leg_balance-friction.json`:
- **Legacy Baseline (`M=5, ELU`):** Original 5-head bootstrapped black-box ELU ensemble.
- **Ours (`M=1, SiLU`):** Single-head physics-structured control-affine SiLU model with phase-space velocity, curvature, and stability regularization.

We then ran two evaluations: (1) our 7-metric dynamics/Jacobian audit ([`evaluate_research_metrics.py`](evaluate_research_metrics.py)) on 256 validation windows from `round25`, and (2) a zero-noise 256-environment MuJoCo policy rollout comparison on `round25/policy.onnx`. All raw outputs are stored in [`assets/figures/metrics_summary.json`](assets/figures/metrics_summary.json), [`assets/figures/metrics_summary.csv`](assets/figures/metrics_summary.csv), and [`assets/figures/policy_eval_summary.json`](assets/figures/policy_eval_summary.json).

### Table 2: World-Model Dynamics, Curvature, Spectral & 128-Step Gradient Benchmark (`M1-M7`)

| Metric | Legacy Baseline (`M=5, ELU`) | Ours (`M=1, SiLU` Control-Affine) | Relative Change |
| --- | ---: | ---: | ---: |
| Dynamics Ensemble Heads (`M`) | `5` | **`1`** | **5x fewer heads** |
| **M1:** Action-Jacobian Rel. Error (Full `64x23`) | **`0.9311 ± 0.0535`** | `0.9968 ± 0.0028` | +7.0% |
| **M1:** Action-Jacobian Rel. Error (`qdot` `29x23`) | **`0.9290 ± 0.0555`** | `0.9967 ± 0.0028` | +7.3% |
| **M1:** Action-Jacobian Rel. Error (Actuated `qdot` `23x23`) | **`0.9212 ± 0.0561`** | `0.9963 ± 0.0029` | +8.2% |
| **M2:** Action-Jacobian Diagonal Positivity Rate (%) | `100.00 ± 0.00` | **`100.00 ± 0.00`** | Guaranteed structurally |
| **M2:** Diagonal Dominance Ratio | **`0.2050 ± 0.0009`** | `0.0920 ± 0.0252` | — |
| **M3:** Taylor Remainder Log-Log Slope (ideal `= 2.0`) | `1.9995 ± 0.0143` | **`2.0001 ± 0.0002`** | **80x lower variance** |
| **M4:** Action Curvature Roughness (`Roughness_a`) ↓ | `30.7573 ± 29.9090` | **`0.0559 ± 0.1911`** | **~550x smoother** |
| **M4:** State Curvature Roughness (`Roughness_s`) ↓ | `242.3967 ± 182.2777` | **`2.5631 ± 1.7892`** | **~95x smoother** |
| **M5:** FFT High-Frequency Energy Ratio | **`0.0087 ± 0.0035`** | `0.0130 ± 0.0016` | — |
| **M6:** 128-Step Gradient Growth Ratio | `0.0079 ± 0.0072` | `0.4438 ± 0.0992` | Less vanishing |
| **M6:** 128-Step Max Gradient Norm ↓ | `32.8206` | **`12.2234`** | **-62.8%** |
| **M6:** 128-Step Gradient Explosion Rate (`> 1e4` or `NaN`) | `0.00%` | **`0.00%`** | Stable |
| **M6:** Rollout Latency (ms / 128 steps, batch 1) | `179.16 ms` | `263.35 ms` | Matrix-vector overhead |
| **M7:** 1-Step Full State MSE ↓ | `0.03835 ± 0.10425` | **`0.02577 ± 0.05797`** | **-32.8%** |
| **M7:** 1-Step Joint Position (`qpos`) MSE ↓ | **`2.74e-5 ± 7.15e-5`** | `3.03e-5 ± 6.45e-5` | Comparable |
| **M7:** 1-Step Joint Velocity (`qvel`) MSE ↓ | `0.08267 ± 0.22406` | **`0.05561 ± 0.12518`** | **-32.7%** |
| **M7:** 8-Step Full State MSE ↓ | `0.05510 ± 0.15333` | **`0.03893 ± 0.08457`** | **-29.3%** |
| **M7:** 8-Step Joint Position (`qpos`) MSE ↓ | **`2.46e-4 ± 6.10e-4`** | `2.75e-4 ± 2.57e-4` | **-58% std** |
| **M7:** 8-Step Joint Velocity (`qvel`) MSE ↓ | `0.11746 ± 0.32456` | **`0.08325 ± 0.17968`** | **-29.1%** |
| **M7:** Forward MSE vs. Jacobian Error Pearson `r` | `-0.108` | `-0.021` | Decoupled |

#### What Table 2 actually tells us

1. **A single structured model (`M=1`) beats the 5-model ensemble (`M=5`) on forward rollout accuracy.** 1-step full state MSE drops by `32.8%` (`0.03835` to `0.02577`), 1-step `qvel` MSE drops by `32.7%` (`0.08267` to `0.05561`), and 8-step state MSE drops by `29.3%` (`0.05510` to `0.03893`). Even on 8-step `qpos` MSE, where the mean is slightly higher (`2.75e-4` vs. `2.46e-4`), the standard deviation across validation windows is 58% smaller.
2. **Derivative smoothness improved by two to three orders of magnitude.** Action curvature roughness dropped ~550x (`30.7573` to `0.0559`), state curvature roughness dropped ~95x (`242.3967` to `2.5631`), and Taylor remainder convergence hit `2.0001 ± 0.0002` (80x tighter variance than the ELU baseline). Over 128 steps, the peak gradient norm is less than half of the baseline (`12.22` vs. `32.82`), and the sensitivity decays gracefully (`0.4438` growth ratio) instead of vanishing almost to zero (`0.0079`).
3. **Why batch-1 latency went up (`263.35 ms` vs. `179.16 ms`).** Even with `M=1`, predicting the full `64 x 23` coupling matrix (`1,472` outputs) and running an `einsum` adds small-kernel overhead at batch size 1 compared to 5 compact `64`-dim linear heads. During batched policy training (`mini_batch_size = 512`), running 1 Transformer/decoder rollout instead of 5 ensemble members still reduces total rollout memory and compute.
4. **The most important negative finding: smoothness and forward MSE do not fix Jacobian magnitude error.** Look at `M1`: both models still sit above `0.92` relative Frobenius error against MuJoCo's true action Jacobian (`0.9968` for Ours vs. `0.9311` for Baseline), and the correlation between per-sample forward MSE and Jacobian error is essentially zero (`r = -0.021` and `-0.108`). Why? Because forward transition losses and curvature penalties make the Jacobian smooth and small, not accurately scaled to MuJoCo's `+15.51` mean diagonal sensitivity. Getting the exact magnitude of `d(s_next)/da` right requires supervising derivatives directly or combining learned dynamics with simulator adjoints.

### Table 3: Downstream Policy Rollout Evaluation on `leg_balance-friction` (256 Envs, Zero Noise)

To see how those world-model differences translate into actual robot control, we evaluated the pre-finetuned base policy alongside both `round25/policy.onnx` checkpoints across 256 phase-distributed environments over the full `leg_balance` episode (`T = 236` control steps, `4.72 s`, friction mu = 0.3, `seed = 42`, `action_noise = 0.0`, `obs_noise = 0.0`, `eval = True`, W&B disabled), using the exact `play_tracking_parallel.post_eval_collected_data` + `G1Kinematics` pipeline.

| Policy Rollout Metric | Base Policy (Pre-Finetune) | Legacy Baseline (`M=5, ELU`) | Ours (`M=1, SiLU`) |
| --- | ---: | ---: | ---: |
| **Success Rate / No-Fall (%)** ↑ | `92.58%` | **`95.70%`** | `93.36%` |
| **Joint Pos Error (`qpos` MAE)** ↓ | `0.0582` | **`0.0574`** | `0.0580` |
| **Joint Vel Error (`qvel` MAE)** ↓ | `0.2982` | `0.2940` | **`0.2876`** |
| **Global Link Pos Error (`gl_pos`)** ↓ | `0.1917` | `0.1981` | **`0.1904`** |
| **Global Link Rot Error (`gl_rot`)** ↓ | `0.0261` | **`0.0248`** | `0.0260` |
| **Roll/Pitch Error (`rp`)** ↓ | `0.0269` | `0.0269` | **`0.0268`** |
| **Root Height Error (`root_height`)** ↓ | `0.0081` | `0.0082` | **`0.0080`** |
| **Trajectory Smoothness (`smoothness`)** ↓ | **`0.000238`** | `0.000267` | `0.000261` |
| **Energy Consumption (`energy`)** ↓ | `1.8623` | `1.8658` | **`1.8508`** |

#### Reading the policy trade-off honestly

Using a single dynamics model (`M=1`), our finetuned policy improved over the pre-finetuned base policy on survival rate (`92.58%` to `93.36%`), `qpos`, `qvel`, `gl_pos`, `gl_rot`, `rp`, `root_height`, and `energy`. Compared against the 5-model `Legacy Baseline`, `Ours (M=1)` came out ahead on 6 of the 9 metrics: joint velocity error (`0.2876` vs. `0.2940`), global link position error (`0.1904` vs. `0.1981`; the `M=5` policy actually got slightly worse than the base policy on `gl_pos`), roll/pitch error (`0.0268`), root height error (`0.0080`), smoothness (`0.000261` vs. `0.000267`), and energy consumption (`1.8508` vs. `1.8658`).

At the same time, `Legacy Baseline (M=5)` clearly did better on no-fall survival rate (`95.70%` vs. `93.36%`) and slightly better on `qpos` (`0.0574` vs. `0.0580`) and `gl_rot` (`0.0248` vs. `0.0260`). That lines up directly with Table 2: the `M=5` baseline had a slightly better action-Jacobian Frobenius error (`0.9311` vs. `0.9968`) and higher diagonal dominance (`0.2050` vs. `0.0920`), which likely gave the policy slightly stronger corrective action gradients near falling states, while our heavily smoothed `M=1` model gave cleaner velocity tracking and lower-energy motion.

---

## 5. Walking Through the Diagnostic Figures

### Figure 1: First-Order Taylor Remainder Convergence

![Taylor Remainder Convergence](assets/figures/1_taylor_convergence.png)

For a twice-differentiable model, the first-order Taylor remainder `R(h) = ||w(x + h*v) - w(x) - h * J(x)v||_2` must shrink as `O(h^2)` (slope 2 on a log-log plot). Both models follow slope 2 on average, but `Ours (M=1, SiLU)` sits roughly two orders of magnitude lower in absolute curvature error with near-zero variance (`2.0001 ± 0.0002` vs. `1.9995 ± 0.0143`), confirming that `SiLU` + JVP curvature regularization removes local second-order roughness.

### Figure 2: 128-Step Rollout Sensitivity Norm

![128-Step Rollout Gradient Norms](assets/figures/2_horizon_128_grad_norms.png)

This plot tracks the exact sensitivity norm `||d(s_hat_{t+k}) / d(a_t)||_F` as an action perturbation propagates forward through 128 autoregressive steps. The `M=5, ELU` baseline spikes early (`max = 32.82`) and then collapses rapidly (`growth ratio = 0.0079`), starving long-horizon credit assignment. `Ours (M=1, SiLU)` stays well below the peak (`max = 12.22`) and keeps a steady sensitivity signal across the entire 128-step horizon (`growth ratio = 0.4438`).

### Figure 3: 1D FFT Spectrum Along Action Rays

![1D FFT Jacobian Spectrum](assets/figures/3_fft_jacobian_spectrum.png)

Here we sweep `a_t + tau * v_a` along 128 points in `[-0.5, 0.5]` and take the 1D FFT of the directional Jacobian `J_a v_a`. While the relative upper-half frequency fraction (`M5`) is `0.0130` vs. `0.0087`, the absolute spectral power of `Ours (M=1, SiLU)` is several orders of magnitude lower across every frequency bin, meaning the directional Jacobian barely oscillates as the action moves.

### Figure 4: Forward MSE vs. Action-Jacobian Error

![Forward MSE vs Jacobian Error](assets/figures/4_jacobian_vs_mse_gap.png)

Plotting per-sample 1-step state MSE against Action-Jacobian relative Frobenius error makes the Gradient Reliability Gap visible directly: points with tiny forward MSE still have Jacobian errors near `1.0` (Pearson `r = -0.021` for Ours, `-0.108` for Baseline). The right panel confirms `100%` diagonal positivity for both trained models on this task, enforced structurally in `Ours`.

### Figure 5: Actuated 23x23 Joint-Velocity Jacobian Heatmaps

![23x23 Action-Jacobian Heatmap Comparison](assets/figures/5_jacobian_heatmap_comparison.png)

Comparing the mean `23 x 23` actuated joint-velocity Jacobian `d(qdot_{t+1})/d(a_t)` side-by-side makes the scale mismatch obvious at a glance. MuJoCo ground truth (left) has strong, sharp diagonal entries (mean `+15.51`). Both neural models trained only on forward rollout trajectories predict much smaller Jacobian entries, explaining why `M1` relative error remains near `0.93-0.99` despite low forward MSE.

---

## 6. Current Scope, Limitations, and Next Steps

To keep the conclusions grounded, a few clear limitations apply to the results above:

- Single task evaluated so far: all full 25-round comparisons here were run on `leg_balance-friction` (mu = 0.3). The other tasks in `config/iteration/` (`near_jump`, `side_leg`, `squat_up`, `swing_arm`, `walk_turn`, mass/CoM shifts, and soft/zeroed KP gains) still need to be evaluated to see how the trade-offs generalize.
- No per-component ablation yet: we changed the architecture (`SiLU` + control-affine + monotone torque saturation + positive diagonal) and the training regularizers (`w_qdot`, `lambda_curv`, `lambda_stab`) together while reducing `M` from 5 to 1. Isolating how much of the 32.8% MSE drop and 550x smoothness gain comes from each individual piece is an open next step.
- Jacobian magnitude remains under-constrained (`M1 ~ 0.997`): forward MSE + curvature regularization fixes gradient smoothness and rollout stability, not the scale of `d(qdot)/da`. The direct next step is hybrid adjoint or derivative supervision (for example, periodically matching sparse finite-difference or analytical simulator Jacobians / adjoints, in the spirit of *AdjointMimic* and *Zhang et al., 2025*) on top of this smooth `M=1` backbone so the policy gets both low-variance gradients and physically accurate sensitivity magnitudes.

---

## 7. Quickstart, Evaluation, and Reproducibility

### Installation

Requires Python `3.11-3.12` (tested with MuJoCo `3.3.1`, JAX `0.4.38`, PyTorch `2.x`, and `uv`):

```bash
# Install dependencies from pyproject.toml / uv.lock
uv sync

# Or install into an existing virtual environment
pip install -e .
```

### 1. Run Iterative Model-Based Policy Finetuning

```bash
# Single task adaptation (e.g., Unitree G1 leg balance on low-friction floor, mu=0.3)
python main_iteration.py \
  --base_config_file config/iteration/base.json \
  --config_file config/iteration/leg_balance-friction.json \
  --exp ours_m1_leg_friction \
  --iteration_num 25
```

### 2. Run the 7-Metric Research Evaluation and Plotting Suite

Compare a legacy `M=5, ELU` checkpoint side-by-side with an `M=1, SiLU` physics-structured checkpoint (the script auto-detects the architecture from `model_state_dict`):

```bash
python evaluate_research_metrics.py \
  --baseline_ckpt storage/logs/legacy_baseline_m5_leg_friction/trained_model/round25/model.pth \
  --ours_ckpt storage/logs/ours_m1_leg_friction/trained_model/round25/model.pth \
  --traj_path storage/logs/ours_m1_leg_friction/saved_traj/round25/trajectory.pkl \
  --config_path config/iteration/leg_balance-friction.json \
  --num_samples 256 \
  --output_dir figures/research_eval

# Self-contained synthetic dry-run (no trained checkpoints required)
python evaluate_research_metrics.py --dry_run --num_samples 16
```

### 3. Policy Rollout Collection and 3D Visualization

```bash
# Collect rollouts and evaluate an ONNX policy in ParallelSimG1TrackingMJX
python play_tracking_parallel.py --config_file config/iteration/leg_balance-friction.json --exp eval_run

# Interactive 3D web visualization with Viser (http://localhost:8080)
python visualize_policy_viser.py storage/policy/leg_balance/policy.onnx storage/mocap/leg_balance.npz
```

### 4. Run Unit and Mathematical Verification Tests

```bash
pytest -v tests/test_state_pipeline.py
pytest -v tests/
```

---

## 8. Repository Structure

| Path | Description |
| --- | --- |
| [`main_iteration.py`](main_iteration.py) | End-to-end iterative MBPF orchestrator (Data Collection -> World Model -> Policy Finetuning) |
| [`utils/network/model.py`](utils/network/model.py) | Control-affine `SiLU` `HistoryModelEnsemble`, torque saturation layer, JVP curvature and stability regularizers |
| [`train_model.py`](train_model.py) | Autoregressive world-model trainer with phase-space velocity, curvature, and spectral stability losses |
| [`train_policy.py`](train_policy.py) | Differentiable policy trainer backpropagating FK and tracking losses through frozen dynamics (`policy.pth` + `policy.onnx`) |
| [`sim_mjx.py`](sim_mjx.py) | Vectorized MuJoCo-on-JAX (`MJX`) and 1-env CPU MuJoCo Unitree G1 simulator with physical perturbations |
| [`play_tracking_parallel.py`](play_tracking_parallel.py) | Parallel ONNX rollout collector and post-rollout kinematics/tracking evaluator |
| [`evaluate_research_metrics.py`](evaluate_research_metrics.py) | Standalone 7-metric Jacobian, Taylor, spectral, 128-step gradient, and MSE evaluation + plotting suite |
| [`config/iteration/base.json`](config/iteration/base.json) | Default training/regularization hyperparameters (`ensemble_num=1`, `w_qdot`, `lambda_curv`, `lambda_stab`) |
| [`tests/test_state_pipeline.py`](tests/test_state_pipeline.py) | Unit tests covering 64-D pipeline, 100% diagonal positivity, Taylor slope-2, and 128-step gradient stability |
| [`assets/figures/`](assets/figures/) | Tracked evaluation figures (PNG) and JSON/CSV summaries (`metrics_summary.*`, `policy_eval_summary.json`) |
