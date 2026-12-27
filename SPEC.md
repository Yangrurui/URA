# URA Technical & Engineering Specification (`SPEC.md`)

> **Source Paper**: *URA: Universal Real-World Adaptation for Humanoid Motion Tracking in Minutes*  
> **arXiv**: `arXiv:2612.29055` (TeX source & PDF verified and archived at `s92:/root/URA-repro/paper/`, timestamp `2026-12-22`)  
> **Project Website**: `https://ura-humanoid.github.io/` (`site.html`, `lab.html`, `narration_en.txt` verified and archived at `s92:/root/URA-repro/paper/`)  
> **Authors**: Haozhe Jia*, Yufan Zhou*, Chunlin Peng*, Youcheng Fan*, Yuan Zhang, Boyu Yue, Haofei Lu, Chenghuai Lin, Yuxuan Ma, Xudong Xu, Jilong Wang, Li Yi†, He Wang†  
> **Affiliations**: Galbot; Shandong University; The University of Hong Kong; Zhongguancun Academy; Shanghai Jiao Tong University; Peking University; Tsinghua University; Beijing Key Laboratory of Embodied Intelligence Foundation Models.  
> **Naming Note**: The arXiv paper and project webpage consistently use **URA** (*Universal Real-World Adaptation*); "AstraBrain URA" is Galbot's external platform branding and does not appear in the LaTeX source.  
> **Convention**: Every hyperparameter or low-level architectural detail not explicitly stated in the paper or website is explicitly tagged `[Not specified in paper]` along with a concrete, implementation-ready engineering recommendation.

---

## 1. Executive Overview & End-to-End Architecture

### 1.1 Core Insight
Standard humanoid motion trackers (PPO/RL or privileged model-based) freeze their weights after simulation training and discard their privileged critics/world models on deployment. **URA** instead:
1. Pretrains a **privilege-free World–Action–Value (WAV) Transformer** across **61 humanoid embodiments** (~8,000 robot-hours of retargeted motion), conditioning on a **722-D dimensionless physical descriptor** $\kappa_r$ and a **50-step proprioceptive history** to infer unobservable dynamics $\xi$ (RMA-style, via an auxiliary decoder discarded at deployment).
2. **Retains the pretrained World + Value engine after deployment** as a reusable dynamics prior.
3. Adapts either **URA's own actor** or **any external differentiable generalist/specialist tracker** (e.g., GEAR-SONIC v1.1, ScaleBFM, or a dance specialist) in **minutes of target-robot rollouts** via a two-stage closed loop: (i) calibrate the World-Model role on real transitions (keeping the context role frozen on known morphologies), and (ii) back-propagate policy gradients through **32-step differentiable imagined rollouts** with Value bootstrapping via a canonical **31-slot joint PD target interface**.

### 1.2 End-to-End Pipeline Flow Diagram

```text
====================================================================================================
PHASE 1: CROSS-EMBODIMENT SIMULATION PRETRAINING (64x RTX 4090, 30k updates, ~8,000 robot-hours)
====================================================================================================
  [61 Humanoid URDFs] + [Nominal Spec Randomization + 5% log-normal noise] ---> Descriptor kappa_r (722-D)
  [Unobservable Dynamics xi: friction, CoM, payloads, joint offsets] ---------> Simulator ONLY (never input!)
  [In-House Retargeted Motions (GMR, 50 Hz)] ---------------------------------> Reference Window g_t

  At each training iteration (1 robot design per GPU, equal per-robot gradient weight, clip=1.0):
    (A) Collect trajectories in simulator (50 Hz) -> Replay Buffer
    (B) World-Model + Context Update (k=8 open-loop rollout, Eq. 2):
          L_wm = (1/8) * sum_{j=1..8} || e(s_hat_{t+j}, s_{t+j}) ||^2 + 0.1 * || xi_hat - xi ||^2
          * xi_hat decoded from pooled H_old via auxiliary decoder (DISCARDED at deployment)
          * Updates: Context Role (M, H) + World-Model Role (S, Q_s) + Morph Encoder + Aux Decoder
    (C) Differentiable Imagination Policy & Critic Update (T=32 rollout, Eq. 3):
          * Roll forward Action Role + frozen Context/WM for T=32 steps (with action & state noise)
          * Analytic tracking reward r_t + survival probability c_t = prod_{i<t}(1 - d_i)
          * J = sum_{t=0..31} gamma^t * c_t * r_t + gamma^32 * c_32 * V(s_hat_32)  (gamma = 0.99)
          * Backprop dJ/dtheta_action through 32 imagined steps (Context & WM frozen)
          * Fit Value Head V (0.9M MLP reading pooled H_old + state + g_t + kappa_r) to TD(lambda=0.95)

====================================================================================================
PHASE 2: POST-DEPLOYMENT REAL-WORLD / TARGET-ENVIRONMENT ADAPTATION (Minutes, Off-Board Single GPU)
====================================================================================================
  Retain: Pretrained WAV (Context + World-Model + Value; Aux SysID decoder DISCARDED)
  Target Policy pi_theta: Either URA's Action Role OR External Tracker (ScaleBFM / SONIC / Specialist)
  Nominal Descriptor kappa_r: Fixed to nominal URDF spec (NO privileged xi)

  For each Adaptation Round r = 1, ..., R:
    [Step 1: Target Rollout Collection on Physical Robot / Target Env (50 Hz)]
      - Run exported policy pi_theta on target hardware (3.2 ms/step on 1 CPU core for URA)
      - Log strictly privilege-free transitions: (o_t, a_{t-1}, a_t, g_t, est. base state S_t)
      - Budget: 4–10 min total (e.g., 1 single 261 s walk, 4 min dance, or 200 clips ~10 min)
      - (Optional: small exploration noise during agile skill acquisition)

    [Step 2: World-Model Calibration (20 grad steps @ 0.03x pretrain LR = 4.8e-5)]
      - Known robot: FREEZE Context Role (M, H) + Morph Encoder (4.63M); train WM Role ONLY (4.23M)
      - Unseen robot: UNFREEZE Context Role + Morph Encoder + WM Role (8.86M)
      - Minimize Eq. 2 with beta = 0 (NO xi term), k = 8 open-loop steps on logged target data
        (optional mixing with nominal sim replicas; 0 replicas matches/exceeds 8 replicas)

    [Step 3: Differentiable Imagination Policy & Critic Update (30 grad steps)]
      - LR: 0.03x pretrain LR -> Actor: 2.4e-5, Critic: 4.8e-5 (scaled down to 0.001x-0.003x for fine single-motion)
      - Initialize EXCLUSIVELY from states visited by the target robot
      - Roll out pi_theta (mapped via 31-slot joint PD targets) through frozen Context + calibrated WM for T=32
      - If no global root localization: apply Reference Forcing (xy or xyz re-anchoring)
      - Backprop dJ/dtheta_pi through 32 steps (+ BC anchor toward initial pi_0 for external generalists)
      - Update Value Head V via TD(lambda=0.95) on imagined rollouts
      - Export updated pi_theta -> Deploy back to robot (2–13 min compute/round on 1x RTX 5090)
```

---

## 2. Notation, Coordinate Systems, Frequencies & Dimensions

### 2.1 Coordinate Frames & Timing
| Property | Exact Specification | Source |
|---|---|---|
| Control frequency | **50 Hz** ($\Delta t = 0.02\text{ s}$) across simulation, training, and real-robot deployment | `app:impl`, `app:real` |
| On-robot inference latency | **3.2 ms / step** on 1 CPU core (ONNX export; max action diff vs PyTorch CPU $= 3.10 \times 10^{-6}$) | `sec:method:wam`, `app:impl` |
| Motion-capture eval rate | **300 Hz** optical MoCap, synced to 50 Hz onboard encoders via 33.3 ms finite-rotation gyro alignment (corr. $0.966\text{--}0.986$, accepted if per-segment fits agree $\le 10\text{ ms}$ and drift $\le 5\text{ ms}$) | `sec:exp-real`, `app:real` |
| Heading frame (robot local) | Pelvis-centered frame with pelvis **horizontal translation $(x,y)$ and yaw removed**, preserving roll, pitch, and height $z$ | `sec:method:setting`, `app:real` |
| World frame | Fixed lab/simulator global frame; reference aligned to robot horizontal position $(x,y)$ and yaw at frame 0 of each continuous play segment | `app:real` |
| Size normalization scale | Length scale $r = h / h_{\mathrm{G1}}$ (or robot nominal height $h$; paper writes "$0.5\,r$ (0.5 m at G1 scale)", implying $r \approx 1.0$ for G1 where $h_{\mathrm{G1}} \approx 1.27\text{--}1.30\text{ m}$; dimensionless $\kappa_r$ normalizes directly by $h, m, g$) | `sec:method:setting`, `app:impl` |

### 2.2 Master Symbol & Dimension Table

| Symbol | Meaning | Exact Dim / Value | Notes / Status |
|---|---|---|---|
| $N_{\text{slot}}$ | Canonical actuated joint slots | **31** | 6 L-leg + 6 R-leg + 3 waist + 2 head + 7 L-arm + 7 R-arm (`fig:morph`) |
| $m_j$ | Joint slot existence mask | $\{0, 1\}$, $j \in \{1,\dots,31\}$ | $m_j=0$ masks absent joint inputs & outputs to 0 (e.g., G1 has 29/31 active, 2 head slots empty) |
| $\kappa_r$ | Dimensionless physical descriptor | $\mathbb{R}^{722}$ | $31 \times 23$ per-slot + $9$ global features |
| $\kappa_{r,j}$ | Per-slot physical features | $\mathbb{R}^{23}$ | Dimensionless via $(h, m, g)$; see §3.1 |
| $\kappa_{r,\mathrm{glob}}$ | Global body proportions | $\mathbb{R}^{9}$ | $\log(h/h_{\mathrm{G1}}), \log(m/m_{\mathrm{G1}})$ + 7 normalized limb ratios |
| $e_j$ | Per-slot physical embedding | $\mathbb{R}^{256}$ | $e_j = m_j\,\mathrm{RMSNorm}(\mathrm{MLP}_{\mathrm{slot}}(\kappa_{r,j}))$ |
| $M$ | Global morphology tokens | $\mathbb{R}^{4 \times 256}$ | Projected from $[\text{masked\_mean}(\{e_j\}), \kappa_{r,\mathrm{glob}}]$ |
| $o_t$ | Proprioceptive observation at step $t$ | $31 + 31 + 3 + 3 = \mathbf{68\text{-D}}$ | Joint pos $q_t \in \mathbb{R}^{31}$, joint vel $\dot{q}_t \in \mathbb{R}^{31}$, root angular vel $\omega_t \in \mathbb{R}^3$, projected gravity $\tilde{g}_t \in \mathbb{R}^3$ (`sec:method:setting`) |
| $a_{t-1}, a_t$ | Canonical PD joint position targets | $\mathbb{R}^{31}$ | One PD target per slot, empty slots masked by $m_j=0$ |
| $[o_i, a_{i-1}]$ | Per-step history token raw input | $68 + 31 = \mathbf{99\text{-D}}$ | Embedded via $\mathrm{Lin}([o_i, a_{i-1}]) \in \mathbb{R}^{256}$ with RoPE |
| $H_{\text{recent}}$ | Recent proprioceptive history tokens | $\mathbb{R}^{10 \times 256}$ | Most recent 10 steps: $i \in \{t-9, \dots, t\}$ (0.20 s) |
| $H_{\text{old}}$ | Older subsampled history tokens | $\mathbb{R}^{8 \times 256}$ | Earlier 40 steps of 50-step window, every 5th frame (e.g., $t-49, t-44, \dots, t-14$, covering 0.20–1.00 s) |
| $S$ | Noisy estimated base state token | $\mathbb{R}^{1 \times 256}$ | Raw input: root height $z/r$ (1) + heading-frame root linear velocity $v_{\text{root}}/r$ (3) = **4-D** (world-model role only; `[Not specified in paper]` whether heading/xy is appended for URA global tracking — note `tab:universal-bench` states URA observes its global position via reference $g_t$ in heading frame) |
| $g_t$ | Future reference motion window | 6 frames: $\{0,1,2,3,4\} \cup \{u\}$, $u \sim \mathcal{U}\{5,\dots,33\}$ | Target body poses (14 tracked bodies in heading frame, size-normalized) + target joint positions (`sec:method:setting`, `app:impl`, `app:real`) |
| $R$ | Reference + policy-side morphology tokens | $N_R + 4$ tokens $\in \mathbb{R}^{(N_R+4)\times 256}$ | Concatenates embedded $g_t$ with 4 policy-side morphology tokens (`sec:method:wam`); $N_R$ `[Not specified in paper]` (recommended: 6 tokens, 1 per reference frame, or 1 pooled token -> 10 or 5 tokens total) |
| $Q_a$ | Action query token | $\mathbb{R}^{1 \times 256}$ | Learned query vector (`[Not specified in paper]` init; std normal $\mathcal{N}(0, 0.02)$) |
| $Q_s$ | State query token | $\mathbb{R}^{1 \times 256}$ | $Q_s = \mathrm{Lin}(a_t)$ |
| $\hat{s}_{t+1}$ | Predicted next state | Proprioception $o_{t+1}$ + base state $S_{t+1}$ (plus root $\Delta xy, \Delta\psi$ for global integration) | Dynamics head reads $Q_s$ and predicts state delta $\Delta\hat{s}_t$ (`sec:method:wam`) |
| $\xi$ | Unobservable dynamics parameters | **8-D** (approx.) | Static friction (1), dynamic friction (1), torso CoM shift (3), hand payload (1–2), default joint angle offset stats (`app:impl`); exact vector packing `[Not specified in paper]` |
| $D, L, n_h, d_{\mathrm{ff}}$ | Transformer dimensions | $D=256, L=4, n_h=4, d_{\mathrm{ff}}=1024$ | 3 parallel role parameter sets per layer (MoT), $d_h = 64$, SwiGLU, RMSNorm |
| $k, T$ | Open-loop WM / Imagination horizons | $k = 8$ (WM loss), $T = 32$ (Imagination BPTT) | 0.16 s and 0.64 s at 50 Hz |
| $\gamma, \lambda, \beta$ | RL & WM loss weights | $\gamma=0.99, \lambda=0.95, \beta=0.1$ (pretrain) / $0$ (adapt) | `sec:method:learning`, `sec:method:practice` |

---

## 3. World–Action–Value (WAV) Transformer Specification

### 3.1 Canonical 31-Slot Layout & 722-D Dimensionless Physical Descriptor $\kappa_r$

#### Canonical 31 Joint Slots (verified from `fig/morph_conditioning.pdf`)
Every humanoid's actuated joints (hands/fingers excluded and held fixed) map to 31 slots across 6 kinematic chains:
1. **Left Leg (6 slots)**: Hip Pitch, Hip Roll, Hip Yaw, Knee, Ankle Pitch, Ankle Roll
2. **Right Leg (6 slots)**: Hip Pitch, Hip Roll, Hip Yaw, Knee, Ankle Pitch, Ankle Roll
3. **Waist / Torso (3 slots)**: Waist Yaw, Waist Roll, Waist Pitch
4. **Head / Neck (2 slots)**: Neck/Head Yaw, Neck/Head Pitch
5. **Left Arm (7 slots)**: Shoulder Pitch, Shoulder Roll, Shoulder Yaw, Elbow, Wrist Roll, Wrist Pitch, Wrist Yaw
6. **Right Arm (7 slots)**: Shoulder Pitch, Shoulder Roll, Shoulder Yaw, Elbow, Wrist Roll, Wrist Pitch, Wrist Yaw

*(Slot mapping validation from `fig/morph_conditioning.pdf`: Unitree G1 = 29 active [2 head empty]; Galbot ET1 = 26 active; Unitree H1 = 19 active [2 ankle roll + 2 waist + 2 head + 6 wrist empty]; PAL TALOS = 30 active [1 waist empty].)*

#### Exact 23 Per-Slot Dimensionless Features $\kappa_{r,j} \in \mathbb{R}^{23}$ (`app:impl`)
For each slot $j \in \{1,\dots,31\}$ (with robot height $h$, total mass $m$ [written $M$ in `app:impl`], gravity $g = 9.81\text{ m/s}^2$):
| Index | Feature | Formula / Definition | Dim |
|---|---|---|---|
| 0 | Existence flag | $m_j \in \{0, 1\}$ | 1 |
| 1–6 | Kinematic chain one-hot | One-hot over `{left_leg, right_leg, waist, left_arm, right_arm, head}` | 6 |
| 7 | Normalized chain depth | $\text{depth}_j / \text{chain\_length}_j \in (0, 1]$ | 1 |
| 8–10 | Joint rotation axis | Unit 3D axis vector in canonical/body frame | 3 |
| 11–13 | Normalized joint position | $(p_{j,x}, p_{j,y}, p_{j,z}) / h$ (default-pose offset relative to pelvis) | 3 |
| 14–16 | Joint angle range & default | $(q_{j,\min}, q_{j,\max}, q_{j,\mathrm{default}})$ in radians | 3 |
| 17 | Log dimensionless stiffness | $\log\!\big(K_{p,j} / (m g h)\big)$ | 1 |
| 18 | Log dimensionless torque limit | $\log\!\big(\tau_{\max,j} / (m g h)\big)$ | 1 |
| 19 | Log dimensionless damping | $\log\!\big(K_{d,j} / (m g h \sqrt{h/g})\big)$ | 1 |
| 20 | Log dimensionless armature | $\log\!\big(I_{\mathrm{arm},j} / (m h^2)\big)$ | 1 |
| 21 | Log dimensionless velocity limit | $\log\!\big(\dot{q}_{\max,j} \cdot \sqrt{h/g}\big)$ | 1 |
| 22 | Subtree mass fraction | $m_{\mathrm{subtree},j} / m$ (mass moved downstream by joint $j$) | 1 |
| **Total** | | *(Absent slots $m_j=0$ are zero-filled)* | **23** |

#### Exact 9 Global Body Features $\kappa_{r,\mathrm{glob}} \in \mathbb{R}^9$ (`app:impl`)
1. $\log(h / h_{\mathrm{G1}})$
2. $\log(m / m_{\mathrm{G1}})$
3. $\text{thigh\_length} / h$
4. $\text{shank\_length} / h$
5. $\text{upper\_arm\_length} / h$
6. $\text{forearm\_length} / h$
7. $\text{torso\_length} / h$
8. $\text{hip\_width} / h$
9. $\text{shoulder\_width} / h$

Total descriptor dimension: $31 \times 23 + 9 = \mathbf{722}$.

#### Hierarchical Morphology Encoder (`sec:method:setting`, `fig:morph`)
- **Per-slot embedding**:
  $$e_j = m_j \cdot \mathrm{RMSNorm}\!\big(\mathrm{MLP}_{\mathrm{slot}}(\kappa_{r,j})\big) \in \mathbb{R}^{256}, \quad j = 1,\dots,31$$
  - `MLP_slot` depth/activation: `[Not specified in paper]` — recommend 2-layer MLP `23 -> 256 -> 256` with SiLU activation.
- **Masked mean pool**:
  $$\bar{e} = \frac{\sum_{j=1}^{31} e_j}{\sum_{j=1}^{31} m_j} \in \mathbb{R}^{256}$$
- **Global morphology tokens**:
  - Context-side tokens $M \in \mathbb{R}^{4 \times 256}$: projected from $[\bar{e}, \kappa_{r,\mathrm{glob}}] \in \mathbb{R}^{265}$ via linear/2-layer MLP to $\mathbb{R}^{4 \times 256}$.
  - Policy-side morphology tokens $M_{\mathrm{act}} \in \mathbb{R}^{4 \times 256}$: concatenated into token group $R$ alongside embedded $g_t$ so the action branch receives global morphology directly without reading world-model tokens (`sec:method:wam`).

---

### 3.2 Sequence Structure, Mixture-of-Transformers (MoT) Backbone & Exact Attention Mask

#### Token Sequence Layout (7 Token Groups)
| Order | Group | Role | # Tokens | Input Construction | Positional Encoding |
|---|---|---|---|---|---|
| 0 | $M$ | Context | 4 | Projected from $[\bar{e}, \kappa_{r,\mathrm{glob}}]$ | Learned/none |
| 1 | $H_{\text{old}}$ | Context | 8 | $\mathrm{Lin}([o_i, a_{i-1}])$ for every 5th frame of steps $[t-49, t-10]$ | **RoPE** (temporal index $i - t$) |
| 2 | $H_{\text{recent}}$ | Context | 10 | $\mathrm{Lin}([o_i, a_{i-1}])$ for steps $t-9, \dots, t$ | **RoPE** (temporal index $i - t$) |
| 3 | $S$ | World Model | 1 | $\mathrm{Lin}(\text{est. }[z_t/r, v_{\text{root},t}/r])$ | None / type embed |
| 4 | $R$ | Action | $N_R + 4$ | Embedded reference window $g_t$ + 4 policy-side morphology tokens | Frame offset embed |
| 5 | $Q_a$ | Action | 1 | Learned action query token | None |
| 6 | $Q_s$ | World Model | 1 | $\mathrm{Lin}(a_t)$ (injected in Pass 2 after $a_t$ is decoded) | None |

#### Exact 7×7 Block Attention Mask (verified from `sec/method/fig_overview.tex` & `lab.html`)
Entry $(i, j) = 1$ means token group $i$ (Query) attends to token group $j$ (Key/Value); $0$ means masked ($-\infty$).

| Query \ Key | $M$ | $H_{\text{old}}$ | $H_{\text{recent}}$ | $S$ | $R$ | $Q_a$ | $Q_s$ | Role |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **$M$** | **1** | 0 | 0 | 0 | 0 | 0 | 0 | Context |
| **$H_{\text{old}}$** | **1** | **1** | **1** | 0 | 0 | 0 | 0 | Context |
| **$H_{\text{recent}}$** | **1** | 0 | **1** | 0 | 0 | 0 | 0 | Context |
| **$S$** | **1** | **1** | **1** | **1** | 0 | 0 | 0 | World Model |
| **$R$** | 0 | 0 | **1** | 0 | **1** | 0 | 0 | Action |
| **$Q_a$** | 0 | 0 | **1** | 0 | **1** | **1** | 0 | Action |
| **$Q_s$** | **1** | **1** | **1** | **1** | 0 | 0 | **1** | World Model |

**Critical Structural Invariants Guaranteed by This Mask**:
1. **Zero leakage from World Model into Policy**: Neither $R$ nor $Q_a$ ever attends to $H_{\text{old}}$, $S$, or $Q_s$.
2. **Minimal Deployment Graph (3.2 ms CPU)**: Because $H_{\text{recent}}$ attends only to $(M, H_{\text{recent}})$ and $(R, Q_a)$ attend only to $(H_{\text{recent}}, R, Q_a)$, the deployed ONNX actor runs **ONLY** on `[M, H_recent, R, Q_a]` (using context weights for `M, H_recent` and action weights for `R, Q_a`), completely omitting `H_old`, `S`, `Q_s`, and the Value head.
3. **No Query Leakage**: No non-query token attends to $Q_a$ or $Q_s$.
4. **Two-Pass Execution Within One Step**:
   - **Pass 1 (Actor)**: Run `[M, H_recent, R, Q_a]` (or full `[M, H_old, H_recent, S, R, Q_a]`) to decode $a_t$ from $Q_a$.
   - **Pass 2 (World Model)**: Embed $a_t$ into $Q_s = \mathrm{Lin}(a_t)$; attend $Q_s$ to `[M, H_old, H_recent, S, Q_s]` (reusing cached K/V of `M, H_old, H_recent, S` across layers!) to decode next-state delta $\Delta\hat{s}_t$. Note that gradients flow cleanly from $\hat{s}_{t+1} \to Q_s \to a_t \to \pi_\theta$ (whether $\pi_\theta$ is URA's own Action role or an external policy!).

#### Mixture-of-Transformers (MoT) Layer Specification (`sec:method:wam`, `app:impl`)
- **Depth**: $L = 4$ Transformer layers (shared across the sequence).
- **Hidden dimension**: $D = 256$.
- **Attention heads**: $n_h = 4$ ($d_h = 64$ per head).
- **Feed-forward network**: SwiGLU with inner width $d_{\mathrm{ff}} = 1024$:
  $$\mathrm{SwiGLU}_r(x) = W_{\mathrm{down},r}\!\big(\mathrm{SiLU}(W_{\mathrm{gate},r} x) \odot (W_{\mathrm{up},r} x)\big)$$
- **Normalization**: Pre-norm **RMSNorm**, role-specific per layer.
- **Role-Specific Weights per Layer** (following Liang et al., MoT 2025):
  Each layer $\ell \in \{1,\dots,4\}$ maintains 3 disjoint parameter sets $r \in \{\mathrm{ctx}, \mathrm{wm}, \mathrm{act}\}$:
  - $\mathrm{RMSNorm}_{1,r}^{(\ell)}$, $W_{Q,r}^{(\ell)}, W_{K,r}^{(\ell)}, W_{V,r}^{(\ell)}, W_{O,r}^{(\ell)} \in \mathbb{R}^{256 \times 256}$
  - $\mathrm{RMSNorm}_{2,r}^{(\ell)}$, $W_{\mathrm{gate},r}^{(\ell)}, W_{\mathrm{up},r}^{(\ell)} \in \mathbb{R}^{1024 \times 256}$, $W_{\mathrm{down},r}^{(\ell)} \in \mathbb{R}^{256 \times 1024}$
  - Tokens are projected into Q/K/V using their own role's projections, concatenated into one sequence for **joint masked multi-head attention**, then routed back to their own role's $W_O$ and SwiGLU FFN.

#### Parameter Count Reconciliation (Exact Verification Against Paper)
| Component | Per-Layer Params | 4-Layer + Heads Total | Paper Reported |
|---|---:|---:|---:|
| 1 MoT Role backbone ($4D^2 + 3Dd_{\mathrm{ff}} + 2D$) | 1,049,088 | 4,196,352 (4.20M) | — |
| **World-Model Role** (4 layers + $S, Q_s$ proj + dynamics head) | — | **~4.23M** | **4.23M** (`app:scratch-wm`, trained params w/ frozen ctx) |
| **Context Role** (4 layers + morph encoder + history proj) | — | **~4.63M** | **8.86M − 4.23M = 4.63M** (`app:scratch-wm`) |
| **Action Role** (4 layers + ref proj + slot-cond readout head) | — | **~4.74M** | **13.6M − 8.86M = 4.74M** (`app:impl`) |
| **Shared Sequence Subtotal** | — | **13.6M** | **13.6M** (`app:impl`) |
| **Value Head (MLP)** | — | **0.9M** | **0.9M** (`app:impl`) |
| **URA WAV Total** | — | **14.5M** | **14.5M** (`app:impl`) |
| *Baseline `Separate` (decoupled WM / Actor / Critic)* | — | *8.9M / 3.5M / 0.9M* | **13.3M** (`app:impl`) |

---

### 3.3 Prediction Heads & Readouts

1. **Slot-Conditioned Action Readout Head (Eq. 1)** (`sec:method:wam`):
   Given final action-query hidden state $h_a \in \mathbb{R}^{256}$ from $Q_a$ and per-slot physical embedding $e_j \in \mathbb{R}^{256}$:
   $$a_{t,j} = m_j \left( \left\langle h_a,\; w_j + \frac{1}{D} W e_j \right\rangle + b_j + \frac{1}{D} \langle c,\; e_j \rangle \right), \quad j = 1, \dots, 31$$
   where:
   - $w_j \in \mathbb{R}^{256}, b_j \in \mathbb{R}$ are canonical per-slot weights/biases ($j=1,\dots,31$);
   - $W \in \mathbb{R}^{256 \times 256}$ and $c \in \mathbb{R}^{256}$ are shared hypernetwork modulation parameters;
   - $D = 256$;
   - $m_j \in \{0,1\}$ zeros out absent joints.

2. **World-Model Dynamics Head** (`sec:method:wam`, `sec:method:learning`):
   - Reads the final hidden state $h_s \in \mathbb{R}^{256}$ of $Q_s$ via a linear/MLP readout (`[Not specified in paper]` exact MLP depth; recommend RMSNorm + 2-layer MLP `256 -> 256 -> d_state` or single Linear layer since WM overhead over 4.20M is only ~0.03M = 30k params, which strongly indicates a **single Linear layer** `256 -> d_state` plus linear input embeds for $S$ and $Q_s$!).
   - Predicts **state delta** $\Delta \hat{s}_t$ (integrated onto current state $\hat{s}_t$ to produce $\hat{s}_{t+1}$):
     - Joint positions $\hat{q}_{t+1} = q_t + \Delta \hat{q}_t$ (31-D, masked by $m_j$)
     - Joint velocities $\hat{\dot{q}}_{t+1} = \dot{q}_t + \Delta \hat{\dot{q}}_t$ (31-D, masked by $m_j$)
     - Root height $\hat{z}_{t+1}$, root orientation / projected gravity / roll-pitch-yaw delta (heading-frame angular velocity $\hat{\omega}_{t+1}$, orientation quaternion/6D integration, horizontal root delta $\Delta\hat{x}, \Delta\hat{y}, \Delta\hat{\psi}$ in heading frame)
     - Heading-frame root linear velocity $\hat{v}_{t+1}$ (3-D)
     - *(Exact parameterization of root orientation integration & state-error weighting in $e(\hat{s}, s)$: `[Not specified in paper]` — recommend: predict $\Delta q$ (31), $\Delta \dot{q}$ (31), $\Delta v_{\text{local}}$ (3), $\Delta \omega_{\text{local}}$ (3), $\Delta z$ (1), local $\Delta p_{xy}$ (2), $\Delta \text{rotvec}$ (3) = 74-D state delta, then reconstruct exact 3D body positions/orientations via differentiable MuJoCo/URDF Forward Kinematics for analytic tracking rewards $r_t$! Note: parameter count check $256 \times 74 + 256 \times 31 + 256 \times 4 \approx 28\text{k} \approx 0.03\text{M}$, matching `4.23M - 4.20M = 0.03M` almost to the exact parameter!)*

3. **Value Head $V$** (`sec:method:wam`, `app:impl`):
   - A small MLP (~**0.9M parameters**) reading:
     - Pooled context-role output over $H_{\text{old}}$ (mean-pooled $\in \mathbb{R}^{256}$, trained by the world-model loss so it encodes inferred dynamics),
     - Current state (proprioception + estimated base state),
     - Reference window $g_t$,
     - Morphology descriptor $\kappa_r$ (or pooled morphology representation).
   - `[Not specified in paper]` exact MLP layer widths for the 0.9M Value head — recommend 3-layer MLP with hidden width 512 and SiLU/ELU + LayerNorm/RMSNorm (e.g., `d_in -> 512 -> 512 -> 512 -> 1`, which is $\sim 0.85\text{--}0.95\text{M}$ params).
   - **Strictly privilege-free**: never receives $\xi$ or ground-truth simulator parameters.

4. **Auxiliary System-Identification Decoder (Pretraining ONLY)** (`sec:method:learning`):
   - Small MLP reading pooled $H_{\text{old}}$ to predict hidden dynamics parameters $\hat{\xi}$.
   - **Discarded completely at deployment and adaptation** ($\beta = 0$).

---

### 3.4 Pretraining Losses, Analytic Rewards, Optimization & Cross-Embodiment Data

#### World-Model Loss (Eq. 2)
Starting from a replayed state $s_t$, roll the world model forward **open-loop** for $k = 8$ steps (feeding each predicted $\hat{s}_{t+j}$ back into the history tokens with the logged actions $a_{t+j}$):
$$\mathcal{L}_{\mathrm{wm}} = \frac{1}{k} \sum_{j=1}^{k} \big\| e(\hat{s}_{t+j}, s_{t+j}) \big\|^2 + \beta \big\| \hat{\xi} - \xi \big\|^2, \quad k = 8,\; \beta = 0.1$$
where $e(\hat{s}_{t+j}, s_{t+j})$ computes size-normalized errors in root and joint positions, orientations, and velocities. Updates **Context Role + World-Model Role + Morphology Encoder + Aux SysID Decoder**.

#### Analytic Tracking Reward & Termination (`app:impl`)
Given imagined state $\hat{s}_t$ (with link poses obtained via differentiable forward kinematics) and target reference frame at time $t$, with robot length scale $r$ ($r=1.0$ at G1 scale):

| Reward Term | Formula | Weight $w$ | Kernel Width $\sigma$ | Notes |
|---|---|---:|---:|---|
| Body height | $w \exp(-\|\Delta z\|^2 / \sigma^2)$ *(or $\exp(-\text{err}/\sigma)$)* | `0.5` | `0.3 * r` | `[Not specified in paper]` exact exponent power (Gaussian $\exp(-e^2/\sigma^2)$ vs $\exp(-e^2/(2\sigma^2))$); recommend standard Gaussian $\exp(-\|x - x_{\text{ref}}\|^2 / \sigma^2)$ per DeepMimic/SuperMimic |
| Body position | Gaussian kernel on tracked link positions | `1.0` | `0.3 * r` | Scaled by $r$ (`0.15` for fine single-motion NDM benchmark) |
| Body rotation | Gaussian kernel on tracked link rotations | `1.0` | `0.4` rad | (`0.2` rad for fine single-motion NDM benchmark) |
| Linear velocity | Gaussian kernel on tracked link linear velocities | `1.0` | `1.0 * r` | Scaled by $r$ |
| Angular velocity | Gaussian kernel on tracked link angular velocities | `1.0` | `3.14` rad/s | — |
| Survival bonus | Constant $+1.0$ per alive step | `+1.0` | — | — |
| Action-rate penalty | $-0.1 \cdot \|a_t - a_{t-1}\|^2$ (or mean squared) | `-0.1` | — | Smooths PD commands |
| Joint-limit penalty | $-10 \cdot \sum_j \max(0, q_j - q_{\max,j}, q_{\min,j} - q_j)$ | `-10.0` | — | Penalizes soft/hard joint limit violations |

- **Termination criterion**: Episode terminates if **any tracked body deviates from the reference by $> 0.5\,r$** ($0.5\text{ m}$ at G1 scale) or when the reference clip ends.
- **Differentiable termination probability $d_t$**: Paper states "computing analytic tracking rewards $r_t$ and termination probabilities $d_t$ from imagined states" (`sec:method:learning`). Exact smooth sigmoid temperature for $d_t$ is `[Not specified in paper]`; recommend $d_t = \sigma\!\big((\max_b \|p_b - p_{b,\text{ref}}\| - 0.5 r) / \tau_d\big)$ with $\tau_d = 0.02\text{--}0.05\,r$ (or hard indicator with straight-through / soft survival).

#### Differentiable Policy Return & Critic Loss (Eq. 3)
Starting from replayed states, roll out the policy through the frozen Context + World-Model roles for **$T = 32$ imagined steps**:
$$J(\theta_\pi) = \sum_{t=0}^{T-1} \gamma^t c_t r_t + \gamma^T c_T V(\hat{s}_T), \qquad c_t = \prod_{i=0}^{t-1} (1 - d_i), \qquad \gamma = 0.99$$
- If a reference clip ends at step $t_{\text{end}} < T$, truncate the sum at $t_{\text{end}}$ and bootstrap with $V(\hat{s}_{t_{\text{end}}+1})$.
- **Imagination Noise**: During imagined rollouts, inject **action noise** $\mathcal{N}(0, 0.1^2)$ and **state noise** $\mathcal{N}(0, 0.01^2\text{ m}^2)$ on root height and $\mathcal{N}(0, 0.05^2\text{ (m/s)}^2)$ on root linear velocity (`app:impl`).
- **Critic Update**: Fit $V$ to **$\lambda$-returns** with $\lambda = 0.95$ (MSE loss against stop-gradient TD($\lambda$) targets computed over the imagined rollout).
- **Gradient Flow**: During policy optimization, gradients $\nabla_{\theta_\pi} J$ back-propagate through all 32 imagined steps into the policy while **Context and World-Model weights remain frozen**.

#### Pretraining Hyperparameters & Cross-Embodiment Data Construction
| Hyperparameter | Exact Paper Value | Notes |
|---|---|---|
| Hardware & updates | **64× RTX 4090 GPUs**, **30,000 updates** | 1 humanoid design per GPU; gradients clipped to norm `1.0` per GPU and averaged with **equal weight per robot** |
| Base LR (1-GPU reference) | WM: `2e-4`, Action: `1e-4`, Critic: `2e-4` | Multiplied by $\sqrt{64} = 8$ for 64 GPUs -> **Peak LRs**: WM **`1.6e-3`**, Action **`8e-4`**, Critic **`1.6e-3`** (verified by `app:ndm`: $0.001\times = 1.6\times 10^{-6}, 8\times 10^{-7}$) |
| LR schedule | **Cosine decay to 3%** over first **78%** of training (23.4k updates), then constant 3% | Terminal pretrain LRs = WM `4.8e-5`, Action `2.4e-5`, Critic `4.8e-5` |
| Optimizer | `[Not specified in paper]` (Adam / AdamW) | Recommend **AdamW**, $\beta=(0.9, 0.999)$, $\epsilon=10^{-8}$, weight decay `1e-4` (or `0.0` for norms/biases) |
| Batch size | Default WM / Imagination = **`1,024 / 1,024`** (`tab:practice-deploy-ablations`) | Verified robust down to `16 / 8` during adaptation |
| Training embodiments | **61 humanoid designs** (18–31 DoF, 3.2–85.2 kg) | Full 61-robot list in §7.1; retargeted via GMR |
| Pretraining corpus | In-house motion dataset, **~8,000 robot-hours** | Also evaluated an ablated LAFAN1-only 61-robot model (`tab:lafan-only`) and held-out **URA-HO** (72 bodies: 24 commercial + 48 generated, LAFAN1 only, excluding 37 commercial test humanoids) |
| Nominal spec augmentation (enters $\kappa_r$) | $K_p, K_d, \tau_{\max}, \dot{q}_{\max} \in [0.7, 1.3]$; armature $\in [0.5, 2.0]$; link masses $\in [0.8, 1.2]$ | Plus **5% log-normal tolerance noise** $\exp(0.05\epsilon), \epsilon\sim\mathcal{N}(0,1)$ applied to $\kappa_r$ during pretraining; fixed to exact nominal URDF at eval/deployment |
| Hidden dynamics randomization $\xi$ (NEVER enters $\kappa_r$) | Static friction $\in [0.3, 1.6]$; dynamic friction $\in [0.3, 1.2]$; default joint offsets $\in \pm 0.01\text{ rad}$; torso CoM shift $x \in \pm 0.025 r$, $y,z \in \pm 0.05 r$; hand payloads $\le 1\text{ kg} \cdot (m/m_{\mathrm{G1}})$ | Randomized per episode; supervised via aux decoder ($\beta=0.1$) during pretraining only |

---

## 4. Minute-Scale Target-Environment Data Collection Protocol

### 4.1 Time & Step Budgets (at 50 Hz = 3,000 steps/min)
| Deployment Scenario | Rollout Duration / Trials | Approximate Steps (50 Hz) | Rounds / Cadence |
|---|---|---|---|
| Real G1 Generalists (ScaleBFM / SONIC) — Single walk | **261 s (~4.35 min)** (LAFAN1 `walk1` subj. 1, 13,066 frames) | ~13,066 steps | Up to 4 rounds (2–13 min compute/round on 1× RTX 5090) |
| Real G1 Generalists — LAFAN1 / HumanTracker subsets | **5–10 min** | 15,000–30,000 steps | Multi-round between trials |
| Real Aged G1 Hard-Dance Specialist | **4 min** | ~12,000 steps | Multi-round |
| Sim Generalists (HumanTracker worn/nominal) | **~10 min** (200 clips; curves also show up to 400 clips) | ~30,000 steps | Periodic updates (also tested few-shot: **1 clip ~1 min** or 1 walk) |
| Sim Generalists (LAFAN1 worn/nominal) | **~10 min** (40 clips) | ~30,000 steps | Periodic updates |
| Sim Agile Aerial Flips (backflip, webster, 360° flip) | **50 trials (~4–6 min of motion)** | ~12,000–18,000 steps | Update after each trial (or every few trials) |
| Sim Unseen Humanoids (Fourier N1, TALOS, URA-HO 7 robots) | **30 trials (~10 min)** on 1 failing motion | ~30,000 steps | Update per trial/round |

### 4.2 Safety, Exploration & Reset Protocol
1. **Data source**: Rollouts are always collected on-policy by the tracker currently being adapted, starting from its official initial checkpoint.
2. **Exploration noise**: Small action exploration noise is added during agile skill acquisition (`sec:method:practice`); exact std `[Not specified in paper]` (recommend $\sigma_{\text{expl}} = 0.02\text{--}0.05\text{ rad}$ or $0.05$ normalized, decaying or zero on evaluation).
3. **Physical safety & capture-area resets**:
   - If the robot falls or reaches the boundary of the motion-capture volume, operators stop the play and manually reset/reposition the robot.
   - Resumed plays start just before the stop point until the clip ends; each continuous play segment aligns the reference horizontal $(x,y)$ and yaw at its own first frame.
   - Before- and after-adaptation evaluations run **within one continuous power cycle** to hold battery/thermal/hardware wear state constant.
4. **Compute separation**: Learning runs **off-board on a single GPU** between physical trials while the robot pauses; only the updated controller weights (e.g., ONNX actor) are transferred back to the robot CPU.

### 4.3 Strict Privilege-Free Observation Checklist

| Category | Signals | Allowed at Deployment / Adaptation? | Role Consumer |
|---|---|:---:|---|
| **Joint Proprioception** | Joint positions $q_t$ (encoders), joint velocities $\dot{q}_t$, previous PD targets $a_{t-1}$ (mapped to 31 slots) | **YES (Required)** | Context ($H$), Actor, WM, Value |
| **IMU Proprioception** | Root angular velocity $\omega_t$ (gyro), projected gravity $\tilde{g}_t$ (IMU roll/pitch) | **YES (Required)** | Context ($H$), Actor, WM, Value |
| **Nominal Specification** | Fixed nominal URDF descriptor $\kappa_r \in \mathbb{R}^{722}$ | **YES (Required)** | Context ($M$), Action ($R$, slot head), Value |
| **Reference Motion** | Future target window $g_t$ (heading frame; re-anchored via Reference Forcing if no localization) | **YES (Required)** | Action ($R$), Value, Analytic Reward |
| **Noisy Base State Est.** | Estimated root height $z_t$ & heading-frame linear velocity $v_t$ (from state estimator or MoCap; robust to $0.15\text{ m/s}$ noise + $0.10\text{ m/s}$ bias; optional `xy`/`xyz` Reference Forcing removes global position/height) | **YES (WM & Value ONLY)** | World Model ($S$), Value (NEVER Actor!) |
| **Hidden Physics $\xi$** | Ground-truth static/dynamic friction ($\mu_s, \mu_d$), actual worn damping ($3K_d$), motor torque decay/lag/backlash, unknown torso/hand payloads, CoM offsets, joint zero-offsets | **STRICTLY FORBIDDEN** | **NEVER** enter Actor, WM, Context, or Value |
| **Simulator-Only Internals** | Ground-truth contact forces/impulses, terrain height maps, uncorrupted sim velocity (when testing estimator-only/proprioceptive-only mode), privileged critic states | **STRICTLY FORBIDDEN** | **NEVER** used at deployment/adaptation |

---

## 5. Minute-Scale World-Model Calibration (Fine-Tuning)

### 5.1 Trainable Scope & Anti-Overfitting Design
| Target Scenario | Frozen Modules | Trainable Modules | Trainable Params | Rationale |
|---|---|---|---:|---|
| **Known Morphology** (e.g., Unitree G1 healthy/aged, worn joints, payloads, agile skills) | **Context Role $(M, H)$** + **Morphology Encoder** (4.63M); Action Role (4.74M) | **World-Model Role $(S, Q_s)$ + Dynamics Head** | **4.23M** | Prevents representation drift & overfitting on small target buffers (`sec:method:practice`, `app:scratch-wm`) |
| **Unseen Morphology** (e.g., Fourier N1, PAL TALOS, URA-HO held-out robots) | Action Role (during WM stage) | **Context Role $(M, H)$ + Morph Encoder + World-Model Role** | **8.86M** | Needed to adapt morphology/history representation to novel kinematics; lifts 7-robot unseen In-House success from 50.0% (frozen ctx) to **54.9%** and AMASS+100STYLE from 21.4% to **32.7%** (`tab:practice-unseen`) |

### 5.2 Calibration Objective, Schedule & Regularization
- **Loss function**: Eq. (2) with **$\beta = 0$** (auxiliary $\xi$ decoder removed) over **$k = 8$ open-loop steps**:
  $$\mathcal{L}_{\mathrm{cal}} = \frac{1}{8} \sum_{j=1}^{8} \big\| e(\hat{s}_{t+j}, s_{t+j}) \big\|^2$$
- **Steps per adaptation round**: **20 gradient steps** (`sec:method:practice`).
- **Learning rate**: **$0.03 \times$ pretraining LR** $= 0.03 \times 1.6\times 10^{-3} = \mathbf{4.8 \times 10^{-5}}$ (`sec:method:practice`; confirmed by `app:ndm` scaling convention).
  - *Exception for high-precision single-motion NDM benchmark*: $0.001\times$ ($1.6\times 10^{-6}$) or $0.003\times$ ($4.8\times 10^{-6}$) (`app:ndm`).
- **Batch size**: Default `1,024`, validated with zero performance loss down to **`32`** or **`16`** (`tab:practice-deploy-ablations`).
- **Target vs. Simulation Data Mixing**:
  - Target transitions may optionally be mixed with nominal simulation transitions (e.g., 8 nominal simulation replicas).
  - **Zero simulation replicas (100% target data)** is explicitly verified to **match or slightly outperform** 8-replica mixing on worn-joint HumanTracker (URA: 82.1% vs 81.5%; ScaleBFM: 77.0% vs 76.3%; SONIC: 86.8% vs 85.5%; ScaleBFM backflip: 49/50 vs 48/50) and is strictly used for all real-robot experiments (`tab:practice-deploy-ablations`, `sec:exp-real`).
- **Offline Calibration Early Stopping (`app:scratch-wm`, `app:ndm`)**:
  - When calibrating offline on a fixed logged dataset, split episodes **80% train / 20% validation**, and select the checkpoint (and LR) minimizing **32-step open-loop validation NSE**.
- **Regularization Details `[Not specified in paper]`**:
  - Explicit KL/L2 parameter anchoring to pretrained WM weights, dropout rate, and replay buffer eviction policy are `[Not specified in paper]`.
  - **Recommended engineering defaults**: Keep all logged target transitions in the adaptation buffer (minutes of data = 15k–30k steps fits easily in RAM/VRAM); AdamW with `weight_decay=1e-4`, gradient norm clip `1.0`, dropout `0.0` (consistent with online 20-step low-LR updates + frozen context role).

---

## 6. Differentiable Imagination Rollout Policy Adaptation

### 6.1 Rollout & Optimization Formulation
1. **Initial State Sampling**: Sample starting states $s_0$ **exclusively from states visited by the target robot** (`sec:method:practice`) along with their preceding 50-step real history buffer.
2. **Imagination Horizon (BPTT)**: Roll out for **$T = 32$ steps** (0.64 s at 50 Hz).
   - *Why $T=32$ (not 64–128)?* `tab:ndm-wm` & `tab:ndm-grad` show calibrated WAV has ultra-low error up to $k=32$ (NSE `0.228` vs NDM `0.372`), whereas open-loop error grows rapidly at $k=64, 128$ (`0.693, 11.2`), driving gradient SNR to `0.00`. Truncating at $T=32$ with Value bootstrapping yields the highest gradient SNR (**0.99**, cosine **0.75**).
3. **Reference Forcing (Localization-Free Mode)** (`sec:method:practice`, `app:practice`):
   - When global root localization is unavailable, translate the reference motion to the robot's current root position in (a) observations, (b) reward/termination criteria, and (c) imagined rollouts:
     - **`xy` forcing**: removes horizontal root offset $(x, y)$, retains height $z$.
     - **`xyz` forcing**: removes full 3D root offset $(x, y, z)$.
4. **Policy Optimization Objective**:
   - **For URA's own actor**:
     $$\max_{\theta_\pi} \; J(\theta_\pi) = \mathbb{E}_{s_0 \sim \mathcal{D}_{\text{target}}} \left[ \sum_{t=0}^{31} \gamma^t c_t r_t(\hat{s}_t, g_t, a_t) + \gamma^{32} c_{32} V_\phi(\hat{s}_{32}) \right]$$
   - **For external generalist trackers** (ScaleBFM, GEAR-SONIC, etc., `sec:method:practice`):
     Add a **TD3+BC-style behavior-cloning anchor** toward the initial pre-adaptation policy $\pi_{\theta_0}$ to prevent forgetting on held-out motions:
     $$\max_{\theta_\pi} \; J(\theta_\pi) - \alpha_{\mathrm{BC}} \, \mathbb{E} \left[ \big\| \pi_{\theta_\pi}(o_t, g_t) - \pi_{\theta_0}(o_t, g_t) \big\|^2 \right]$$
     - Exact BC weight $\alpha_{\mathrm{BC}}$ and whether evaluated on imagined states vs replay states: `[Not specified in paper]`.
     - **Recommended default**: Normalize $J$ scale or set $\alpha_{\mathrm{BC}} \in [0.1, 1.0]$ on action MSE (in radians$^2$) over imagined steps (or target replay states + random reference clips) so BC gradient norm is ~10–30% of imagination return gradient norm; set $\alpha_{\mathrm{BC}} = 0$ for single-motion specialist tasks (e.g., hard dance, backflip).
5. **Critic Update**:
   - Update Value Head $V_\phi$ (0.9M params) on the imagined 32-step rollouts using **TD($\lambda$) targets with $\lambda = 0.95$**, $\gamma = 0.99$.

### 6.2 Adapter Interface for External Policies
- **Canonical 31-Slot Action Bridge**: Map the external tracker's $N_{\text{dof}}$ joint PD targets (e.g., 29 joints on Unitree G1) directly into the corresponding active slots of the 31-slot vector $a_t$ (with empty slots zeroed). Convert between the external policy's action scaling/offset convention (e.g., $q_{\text{target}} = q_{\text{default}} + \text{scale} \cdot a_{\text{raw}}$) and WAV's canonical joint-target space via a differentiable affine transform so $\partial a_t / \partial \theta_\pi$ propagates cleanly!
- **Differentiable Observation Adapter**: At each imagined step $t=0,\dots,31$, construct the external tracker's own input observation vector $(o_t^{\text{ext}}, g_t^{\text{ext}})$ **differentiably** from the WAV imagined state $\hat{s}_t$ and reference clip.
- **Which External Weights Are Updated?** (`app:practice`, *"Adapting large external policies"*):
  - For **encoder–decoder policies** (e.g., GEAR-SONIC 1.1): **freeze the motion encoder**, update the **action head / decoder** weights.
  - For **MLP / non-encoder-decoder trackers** (e.g., ScaleBFM, dance specialist): update trainable policy/decoder weights (full actor or action decoder; `[Not specified in paper]` whether ScaleBFM freezes its input normalizer — **strongly recommend freezing running observation normalizer statistics** during minute-scale adaptation to prevent distribution shift!).
  - Note: URA updates existing tracker weights directly (**no LoRA or external residual action network** is added, unlike ASAP).

### 6.3 Adaptation Hyperparameters & Stability Techniques
| Parameter / Technique | Exact Paper Value | Notes / Recommendation |
|---|---|---|
| Steps per round | **20 WM steps + 30 Policy & Critic steps** | `sec:method:practice` |
| Learning rates (standard) | **$0.03 \times$ pretraining LR**: WM `4.8e-5`, Critic `4.8e-5`, Actor `2.4e-5` | For high-accuracy single-motion fine-tuning (`app:ndm`): `0.001x` (`1.6e-6 / 1.6e-6 / 8e-7`) or `0.003x` (`4.8e-6 / 4.8e-6 / 2.4e-6`) |
| Imagination batch size | Default `1,024`; verified down to **`8`** (`tab:practice-deploy-ablations`) | `16` (WM) / `8` (imagination) achieves identical `29/30` G1 backflip success |
| Gradient clipping | **Global norm clip `1.0`** (`app:impl`) | Applied to WM, Critic, and Actor updates |
| World-model ensemble | **Not used** (single WAV Transformer) | Multi-robot pretraining + 8-step open-loop loss + frozen context replaces ensembling |
| Symlog / Two-hot Value | **Not specified / Not used** (`[Not specified in paper]`) | Standard scalar MLP critic $V$ trained with MSE to TD($\lambda=0.95$) returns; optional Huber loss or value target clipping if unstable |
| Imagination noise | Action noise $\sigma=0.1$; state noise $0.01\text{ m}$ (height), $0.05\text{ m/s}$ (lin vel) | Regularizes policy against exploiting single-point WM inaccuracies (`app:impl`) |
| Target critic / Polyak | `[Not specified in paper]` | Recommend EMA target critic ($\tau = 0.005\text{--}0.02$) or stop-grad TD($\lambda$) for stability |

---

## 7. Evaluation Benchmarks, Hardware Mismatch Protocols & Exact Metric Formulas

### 7.1 Embodiments & Motion Suites
- **61 Pretraining Humanoids** (`18–31 DoF`, `3.2–85.2 kg`, full list verified from `fig/robot_gallery.pdf` & `lab.html`):
  `ROBOTIS OP3` (20, 3kg), `Stanford ToddlerBot` (22, 3kg), `HighTorque Mini Pi Plus` (22, 11kg), `Berkeley Humanoid Lite` (22, 16kg), `HighTorque Hi` (21, 18kg), `Open Sprite` (30, 15kg), `Primebot Q1` (22, 17kg), `Booster K1` (22, 19kg), `THMOS MOS9` (18, 13kg), `Noetix Bumi` (21, 17kg), `RoboParty Origin/RPO` (23, 34kg), `Booster T1` (23, 35kg), `Booster T1 29-DoF/full arms` (27, 34kg), `Noetix N2` (18, 33kg), `Leju Roban S14` (21, 29kg), `Unitree R1 Air` (20, 27kg), `Unitree R1` (26, 29kg), `Unitree G1` (29, 33kg), `Galbot ET1` (26, 32kg), `Leju Roban S17` (21, 39kg), `RoboParty RP1 28-DoF` (28, 41kg), `RoboParty RP1 24-DoF` (24, 39kg), `AgiBot Lingxi X2` (31, 42kg), `Unitree G1-PL 31-DoF` (31, 35kg), `EngineAI PM01` (24, 41kg), `MagicBot Z1` (23, 39kg), `BXI Elf3` (29, 38kg), `Noetix E1` (24, 42kg), `EngineAI PM01 EDU` (24, 41kg), `BXI Elf2` (25, 31kg), `Booster T2` (31, 42kg), `IIT ergoCub` (31, 57kg), `LimX TRON 2 (B)` (26, 68kg), `LimX TRON 2 (A)` (26, 67kg), `PNDbotics Adam Lite` (25, 58kg), `Lumos LUS2` (28, 58kg), `Fourier GR3` (31, 71kg), `LimX Oli EDU` (31, 52kg), `Fourier GR1-T1` (31, 53kg), `LimX Luna` (27, 56kg), `RobotEra XBot-L7` (29, 59kg), `Fourier GR1` (31, 54kg), `Leju Kuavo S45` (28, 52kg), `X-Humanoid TienKung DEX` (25, 61kg), `Leju Kuavo S52` (29, 63kg), `RobotEra Star1` (31, 64kg), `X-Humanoid TienKung` (20, 62kg), `AgiBot A3` (30, 58kg), `Unitree H1-2` (27, 67kg), `Unitree H2X` (31, 68kg), `Leju Kuavo S54` (29, 67kg), `EngineAI T800` (25, 85kg), `AgiBot A3 Ultra` (31, 60kg), `Fourier GR2` (29, 63kg), `Unitree H2` (29, 72kg), `DEEP Robotics DR02 Pro` (29, 78kg), `EngineAI T800 Pro 25-DoF` (25, 85kg), `EngineAI T800 Pro 29/43-DoF` (29, 85kg), `Unitree H1` (19, 52kg), `Apptronik Apollo` (31, 81kg), `Unitree H2 Plus` (31, 77kg).
- **4 Unseen Adaptation Bodies** (excluded from 61-body pretraining):
  `Fourier N1` (23 DoF, 40 kg), `Walker TienKung 2 Pro` (30 DoF, 91 kg), `PAL TALOS` (30 DoF, 93 kg), `Boston Dynamics Atlas` (30 DoF, 182 kg).
- **Simulation Evaluation Suites** (MuJoCo at 50 Hz for tracking eval; Isaac Lab for agile/unseen adaptation):
  - **HumanTracker G1**: 2,500 clips (adaptation splits 200 clips ~10 min, held-out evaluation on remaining split).
  - **In-House** (avg 254 clips/robot), **AMASS** (189 clips/robot), **100STYLE** (78 clips/robot), **LAFAN1** subject 4 (53 filtered / 75 total 1,000-frame segments: `dance2, fightAndSports1, run2, sprint1, walk2, walk3`; worn-joint benchmark uses 51 test segments).
  - **HumanoidNDM Benchmark**: 15 single-motion G1 tasks (5 motions × 3 dynamics perturbations), 201 rounds, 3 seeds.
- **Real-Robot Held-Out Test Set**:
  - 10 clips (**148.9 s** total): 6 LAFAN1 subject 4 walks (`walk2, walk3`, 12.1–18.3 s each) + 4 HumanTracker Daily clips (10.0–17.8 s each), played twice from frame 0 with zero overlap with adaptation data.

### 7.2 Hardware Mismatch & Perturbation Protocols
1. **Physical Aged Unitree G1**: Heavily worn unit with elevated joint friction, backlash, and actuator lag. Quantified degradation: wrist pitch encoders stuck >99% of frames (reading-to-command slope `0.07` and `0.13` vs `0.95` and `0.97` on healthy G1); wrist yaw responds `4–8×` slower (`app:real`). Also tested: G1 wearing a head costume, G1 with software-lowered hip/knee leg gains, and Galbot ET1.
2. **Simulation Worn-Joint Protocol** (`sec:exp-setup`): Add passive viscous torque $\tau_{\text{wear},j} = -2 K_{d,j} \dot{q}_j$ on all **8 hip (pitch, roll, yaw) + knee joints** of G1 -> triples effective damping to **$3 K_d$** (far outside pretraining $[0.7, 1.3] K_d$), unannounced to the controller.
3. **Unmodeled Multi-Factor Dynamics Shift** (`app:impl`): Static/dynamic friction $= 0.6 / 0.5$, **+4 kg torso payload**, motor gains scaled by **$0.85\times$**, while $\kappa_r$ remains nominal.
4. **Unmodeled Payloads**: Zero-shot backpack `+3.45 kg` and `+7 kg` on G1 (`app:payload`); adaptation on dance + hand payload and jog + `15 kg` torso payload (`tab:practice-seeds`).
5. **State-Estimator Drift & Noise** (`app:practice`): Random-walk velocity bias, integrated horizontal drift, and height noise:
   - *Low*: `0.05 m/s` noise, `0.03 m/s` bias.
   - *High*: `0.15 m/s` noise, `0.10 m/s` bias.

### 7.3 Exact Mathematical Formulas for All Evaluation Metrics

1. **Tracking Success Rate ($\text{Succ.}$, %)**:
   A clip of length $L_{\text{clip}}$ succeeds if and only if for every frame $t \in \{1,\dots,L_{\text{clip}}\}$ and every tracked body $b \in \mathcal{B}$ ($|\mathcal{B}|=14$ on G1):
   $$\max_{t,\, b \in \mathcal{B}} \big\| p_{t,b}^{\text{world}} - p_{t,b}^{\text{ref,world}} \big\|_2 \le 0.5\, r \quad (0.5\text{ m at G1 scale})$$
   (Equivalently: completes the full reference clip without early fall/deviation termination.)

2. **Local Mean Per-Joint / Keypoint Position Error ($\text{MPJPE}$ / $\text{L-MPKPE}$, cm)**:
   Let $R_z(\psi_t)$ be the yaw rotation aligning the robot's pelvis heading to the reference pelvis heading, and $p_{t,\text{pelvis}}$ the pelvis position. Removing per-frame pelvis translation and yaw:
   $$\tilde{p}_{t,b} = R_z(-\psi_t)\big(p_{t,b} - p_{t,\text{pelvis}}\big)$$
   $$\mathrm{MPJPE} = \frac{1}{T |\mathcal{B}_{\text{local}}|} \sum_{t=1}^{T} \sum_{b \in \mathcal{B}_{\text{local}}} \big\| \tilde{p}_{t,b} - \tilde{p}_{t,b}^{\text{ref}} \big\|_2$$
   *(On real G1, computed from 29 joint encoders + IMU roll/pitch via exact FK; `app:real` notes 13 non-root bodies in the main protocol, and Table S2 notes mean over 14 bodies with pelvis $= 0$ for the walk1 breakdown: L/R hip, L/R knee, L/R ankle, torso, L/R shoulder, L/R elbow, L/R wrist [+ pelvis].)*

3. **Global Mean Per-Joint / Keypoint Position Error ($\text{G-MPJPE}$ / $\text{G-MPKPE}$, cm) & P95**:
   Align the reference horizontal pelvis position $(x_0, y_0)$ and yaw $\psi_0$ to the robot **only at the first frame** of each continuous play segment (no subsequent re-alignment, so G-MPJPE captures accumulated global drift):
   $$\mathrm{G\text{-}MPJPE} = \frac{1}{T |\mathcal{B}|} \sum_{t=1}^{T} \sum_{b \in \mathcal{B}} \big\| p_{t,b}^{\text{world}} - p_{t,b}^{\text{ref,aligned}} \big\|_2, \quad |\mathcal{B}| = 14$$
   **G-MPJPE P95**: 95th percentile over frames $t$ of the per-frame mean global error $\frac{1}{|\mathcal{B}|}\sum_b \|p_{t,b}^{\text{world}} - p_{t,b}^{\text{ref,aligned}}\|_2$.

4. **Joint Angle MAE & RMSE (rad or deg)**:
   $$\mathrm{Joint\;MAE} = \frac{1}{T N_{\text{dof}}} \sum_{t=1}^{T} \sum_{j=1}^{N_{\text{dof}}} |q_{t,j} - q_{t,j}^{\text{ref}}|, \qquad \mathrm{Joint\;RMSE} = \sqrt{\frac{1}{T N_{\text{dof}}} \sum_{t=1}^{T} \sum_{j=1}^{N_{\text{dof}}} (q_{t,j} - q_{t,j}^{\text{ref}})^2}$$

5. **Root & End-Effector Errors** (`tab:real-g1`):
   - **Root height MAE**: $\frac{1}{T} \sum_t |z_{t,\text{pelvis}} - z_{t,\text{pelvis}}^{\text{ref}}|$
   - **Root yaw MAE**: $\frac{1}{T} \sum_t |\operatorname{wrap}(\psi_t - \psi_t^{\text{ref}})|$
   - **3D root orientation error**: mean geodesic angle $2 \arccos(|\langle \mathbf{q}_t, \mathbf{q}_t^{\text{ref}} \rangle|)$
   - **End-effector error**: local MPJPE restricted to the 4 end-effectors (L/R ankles + L/R wrists).

6. **World-Model Open-Loop $k$-Step Normalized Squared Error (NSE)**:
   $$\mathrm{NSE}(k) = \frac{\sum_{t, d} (\hat{s}_{t+k,d} - s_{t+k,d})^2}{\sum_{t, d} (s_{t+k,d} - \bar{s}_d)^2} \quad \text{(variance-normalized squared error over predicted state dims)}$$

7. **Bias-Corrected Policy-Gradient SNR & Cosine Similarity** (`app:ndm`):
   Over $K=16$ disjoint minibatches of 256 start states (4,096 total) with minibatch gradients $g_1, \dots, g_K$, sample mean $\bar{g}$, and sample covariance $\Sigma$:
   $$\mathrm{SNR} = \frac{\|\bar{g}\|^2 - \operatorname{tr}(\Sigma)/K}{\operatorname{tr}(\Sigma)}, \qquad \mathrm{Cos} = \frac{1}{K} \sum_{i=1}^{K} \frac{\langle g_i, \bar{g}_{-i} \rangle}{\|g_i\|\,\|\bar{g}_{-i}\|}$$

8. **Agile Ground-Contact Verification Checks** (`app:agile_motions`):
   All four must hold: (i) $\max_t \text{G-MPJPE}_t \le 0.5\text{ m}$; (ii) $\ge 3$ frames show clear inversion; (iii) realized rotation agrees with reference; (iv) during final 0.5 s, pelvis is upright, meets height criterion, angular speed $< 2.5\text{ rad/s}$, and ground contact is maintained.

---

## 8. Complete Baseline & Ablation Results (Original Numbers)

### 8.1 Real-World Hardware Matrix (Table 1, `tab:real-matrix`)
Healthy & Aged Unitree G1, ~5–10 min real rollouts, evaluated on 10 held-out clips (bottom row: 4 min hard dance specialist, not held-out):

| Robot & Adaptation Data | Policy | MPJPE (cm) $\downarrow$ | G-MPJPE (cm) $\downarrow$ | Joint MAE (rad) $\downarrow$ |
|---|---|---:|---:|---:|
| Healthy G1, single walk | ScaleBFM | 3.70 $\to$ 3.60 (-3%) | 51.5 $\to$ 47.9 (-7%) | 0.098 $\to$ 0.096 (-1%) |
| Healthy G1, single walk | SONIC | 3.36 $\to$ 3.28 (-3%) | 64.6 $\to$ 59.8 (-7%) | 0.113 $\to$ 0.111 (-2%) |
| Healthy G1, LAFAN1 | ScaleBFM | 3.74 $\to$ 3.75 (±0%) | 50.8 $\to$ 41.4 (-19%) | 0.098 $\to$ 0.098 (-1%) |
| Healthy G1, LAFAN1 | SONIC | 3.53 $\to$ 3.37 (-5%) | 61.6 $\to$ 58.3 (-5%) | 0.116 $\to$ 0.110 (-6%) |
| Healthy G1, HumanTracker | ScaleBFM | 3.73 $\to$ 3.58 (-4%) | 49.0 $\to$ 43.9 (-10%) | 0.098 $\to$ 0.096 (-2%) |
| Healthy G1, HumanTracker | SONIC | 3.35 $\to$ 3.35 (±0%) | 69.4 $\to$ 58.2 (-16%) | 0.113 $\to$ 0.108 (-5%) |
| Aged G1, single walk | ScaleBFM | 3.82 $\to$ 4.14 (+8%) | 56.6 $\to$ 44.5 (-21%) | 0.105 $\to$ 0.107 (+1%) |
| Aged G1, single walk | SONIC | 4.11 $\to$ 4.00 (-3%) | 94.8 $\to$ 74.8 (-21%) | 0.134 $\to$ 0.133 (±0%) |
| Aged G1, LAFAN1 | ScaleBFM | 3.78 $\to$ 3.60 (-5%) | 51.1 $\to$ 44.8 (-12%) | 0.100 $\to$ 0.096 (-3%) |
| Aged G1, LAFAN1 | SONIC | 4.21 $\to$ 3.96 (-6%) | 90.9 $\to$ 81.9 (-10%) | 0.137 $\to$ 0.135 (-2%) |
| Aged G1, HumanTracker | ScaleBFM | 3.96 $\to$ 3.56 (-10%) | 56.9 $\to$ 48.6 (-15%) | 0.111 $\to$ 0.100 (-10%) |
| Aged G1, HumanTracker | SONIC | 4.23 $\to$ 4.14 (-2%) | 81.0 $\to$ 74.7 (-8%) | 0.138 $\to$ 0.145 (+5%) |
| **Aged G1, hard dance† (4 min)** | **Specialist** | **4.87 $\to$ 4.62 (-5%)** | **149 $\to$ 46.9 (-69%)** | **0.127 $\to$ 0.121 (-5%)** |

- **Three MoCap-Reconstructed Real G1 Dances (`fig:real-ghost`)**:
  - Dance (a): Before falls at `26.5 s` $\to$ After completes full `70.9 s` in one take.
  - Dance (b): Before `3` manual resets after ~`3 m` drift (`2.9 m` by `13.4 s`) $\to$ After one take (`69.4 s`), mean drift `1.04 -> 0.42 m`.
  - Dance (c): Before `2` falls $\to$ After completes full `76.3 s` without a fall.

### 8.2 Real G1 261 s Walking Study & World-Model Calibration Accuracy (`tab:real-g1`, `tab:real-g1-bodyparts`, `lab.html`)
- **4 rounds on physical G1 (ScaleBFM + URA WAV, 0 sim replicas)**:
  - G-MPJPE mean: `93.16 -> 72.32 cm` (**-22.4%**); G-MPJPE P95: `264.03 -> 169.91 cm` (**-35.6%**).
  - Root height MAE: `2.22 -> 1.67 cm` (**-24.6%**); Root yaw MAE: `4.40° -> 2.44°` (**-44.7%**); 3D root orientation: `7.44° -> 5.56°` (**-25.3%**).
  - Local MPJPE: `3.33 -> 2.95 cm` (**-11.4%**); End-effector: `5.62 -> 4.88 cm` (**-13.2%**); Joint MAE: `5.79° -> 5.02°` (**-13.4%**); Joint RMSE: `7.59° -> 6.45°` (**-15.1%**).
  - Largest body-part gains: L/R knee `-21.7% / -20.6%` (`3.72->2.91 / 4.10->3.26 cm`), L/R ankle `-16.9% / -16.6%` (`6.45->5.36 / 7.45->6.21 cm`), L/R hip `-11.8% / -11.8%` (`1.27->1.12 / 1.26->1.12 cm`), torso `-13.5%`, R wrist `-13.3%`, L elbow `+4.1%` (only regression among 13 bodies).
- **Real G1 Open-Loop 32-Step World-Model Prediction (`lab.html` `WMERR`, 6,385 windows / 31 held-out segments)**:
  - Leg-joint RMSE (12 joints): step 1 `0.0097 -> 0.0041 rad`, step 8 `0.0385 -> 0.0119 rad`, step 32 (0.64 s) **`0.0831 -> 0.0220 rad`** (**-73.5%**).
  - Root $xy$ drift error: step 32 **`0.0669 -> 0.0262 m`** (**-60.8%**).
  - 32-step open-loop test loss on `walk1` (123 train / 31 test segs, `app:scratch-wm`): Pretrained WAV **`2.19`** vs best from-scratch `4.61`.

### 8.3 Simulation Universal Adaptation Benchmark (Table 2, `tab:universal-bench` & `tab:humantracker`)
~10 min target rollouts (200 clips on HumanTracker; LAFAN1 51 test segs worn / 75 nominal):

| Benchmark & Setting | Policy | Success (%) $\uparrow$ | MPJPE (cm) $\downarrow$ | G-MPJPE (cm) $\downarrow$ | Joint MAE (rad) $\downarrow$ |
|---|---|---:|---:|---:|---:|
| HumanTracker, worn joints | URA | 58.8 $\to$ **82.1** (+23.3) | 11.64 $\to$ 3.61 (-69%) | 75.3 $\to$ 12.8 (-83%) | 0.228 $\to$ 0.128 (-44%) |
| HumanTracker, worn joints | ScaleBFM | 70.7 $\to$ **83.6** (+12.9) | 3.50 $\to$ 2.25 (-36%) | 86.1 $\to$ 56.9 (-34%) | 0.123 $\to$ 0.100 (-19%) |
| HumanTracker, worn joints | SONIC 1.1 | 72.5 $\to$ **86.8** (+14.3) | 7.30 $\to$ 2.97 (-59%) | 119.1 $\to$ 78.7 (-34%) | 0.174 $\to$ 0.113 (-35%) |
| HumanTracker, nominal | URA | 86.4 $\to$ 86.9 (+0.5) | 2.92 $\to$ 2.83 (-3%) | 10.3 $\to$ 8.6 (-17%) | 0.117 $\to$ 0.114 (-3%) |
| HumanTracker, nominal | ScaleBFM | 86.4 $\to$ 87.8 (+1.4) | 2.05 $\to$ 1.96 (-4%) | 49.7 $\to$ 48.6 (-2%) | 0.093 $\to$ 0.088 (-5%) |
| HumanTracker, nominal | SONIC 1.1 | 89.6 $\to$ **90.3** (+0.7) | 2.58 $\to$ 2.40 (-7%) | 68.0 $\to$ 68.4 (+1%) | 0.103 $\to$ 0.101 (-2%) |
| LAFAN1, worn joints | URA | 27.5 $\to$ 41.2 (+13.7) | 17.25 $\to$ 13.01 (-25%) | 191.9 $\to$ 152.0 (-21%) | 0.334 $\to$ 0.293 (-12%) |
| LAFAN1, worn joints | ScaleBFM | 27.5 $\to$ **47.1** (+19.6) | 8.91 $\to$ 4.48 (-50%) | 215.9 $\to$ 148.8 (-31%) | 0.267 $\to$ 0.193 (-28%) |
| LAFAN1, worn joints | SONIC 1.1 | 23.5 $\to$ 43.1 (+19.6) | 19.26 $\to$ 11.14 (-42%) | 277.1 $\to$ 225.9 (-18%) | 0.375 $\to$ 0.299 (-20%) |
| LAFAN1, nominal | URA | 45.3 $\to$ 50.7 (+5.4) | 11.80 $\to$ 9.60 (-19%) | 147.4 $\to$ 120.9 (-18%) | 0.278 $\to$ 0.251 (-10%) |
| LAFAN1, nominal | ScaleBFM | 69.3 $\to$ 69.3 (±0.0) | 2.84 $\to$ 2.88 (+1%) | 100.4 $\to$ 92.5 (-8%) | 0.168 $\to$ 0.164 (-2%) |
| LAFAN1, nominal | SONIC 1.1 | 66.7 $\to$ **72.0** (+5.3) | 6.07 $\to$ 4.35 (-28%) | 192.9 $\to$ 173.0 (-10%) | 0.223 $\to$ 0.184 (-17%) |

- **HumanTracker G1 Official Leaderboard (`tab:humantracker`)**: SONIC 1.1 `89.60% / 0.1035 rad`; HEFT `88.08% / 0.0625 rad`; MimicLite 1.1 `77.96% / 0.0898 rad`; SuperMimic `80.28% / 0.0807 rad`; ScaleBFM `86.44% / 0.0934 rad`; G1-only WAV `85.08% / 0.1347 rad`; URA zero-shot `86.44% / 0.1173 rad`; URA + adapt `87.00% / 0.1086 rad`; ScaleBFM + WAV `87.80% / 0.0882 rad`; **SONIC 1.1 + WAV `90.32% / 0.1013 rad`**.
- **Few-shot worn-joint HT**: URA `58.8% -> 79.9%` (`11.64 -> 4.30 cm`) after **1 clip**; SONIC 1.1 `72.5% -> 82.3%` (`7.30 -> 4.32 cm`) after **1 single 261 s walk** (and `85.7%` when adapted on LAFAN1 subset).
- **ScaleBFM G1 Backflip under dynamics shift (`fig:engine`c)**: Frozen `54%`, Frozen WM `62%`, **URA online calibration `96%`** (144/150 across 3 seeds, 120/120 in trials 11–50).

### 8.4 Core Ablations (Original Numbers)

#### Single-Robot vs. 61-Humanoid World–Value Model (`tab:engine-compare`, worn-joint G1)
| Metric | Single Robot (G1) | 61 Humanoids (URA) | Relative Gain |
|---|---:|---:|---|
| Dynamics 32-step NSE, before practice $\downarrow$ | 0.941 | **0.584** | **-37.9%** |
| Dynamics 32-step NSE, after 40 trials $\downarrow$ | 0.613 | **0.485** | **-20.9%** |
| Critic TD error $\downarrow$ | 0.964 | **0.718** | **-25.5%** |
| ScaleBFM return gain $\Delta J$ $\uparrow$ | +0.003 | **+0.095** (+0.0946) | **~30× larger** |
| Improved probe motions $\uparrow$ | 6/8 | **8/8** | All probes |
| Backflip successes (/33, high / low est. noise) $\uparrow$ | 19 / 28 | **31 / 30** | +12 / +2 |

#### Critical Component Ablations (`tab:practice-ablation`, `tab:practice-deploy-ablations`, `tab:scratch-wm`)
| Ablation | G1 Backflip (gap, /30) | N1 Jog (gap, /30) | G1 Backflip (no gap, /10) |
|---|---:|---:|---:|
| **URA (cross-body WAV)** | **29/30** | **26/30** | **10/10** |
| Target rollouts only (0 sim replicas) | 26/30 | — | — |
| Single-G1 world model | 26/30 | n/a | 7/10 |
| World model reset (from scratch) | 0/30 | 0/30 | 0/10 |
| World model frozen | 0/30 | 0/30 | 0/10 |
| Simulated replicas only | 0/30 | 0/30 | 10/10 |

- **Offline Pretrained vs. Scratch WM+V on Identical Worn-Joint Data (`tab:scratch-wm`, ScaleBFM, 3 seeds)**:
  - *HumanTracker*: Pretrained (`4.23M` params) val NSE `0.081 ± 0.009`, Success **`83.4 ± 0.8%`**, MPJPE `2.32 cm`, G-MPJPE `59.3 cm` vs Scratch (`8.86M`) val NSE `0.106 ± 0.012` (train `0.025`, overfits), Success `80.6 ± 1.1%`, MPJPE `2.64 cm`, G-MPJPE `74.5 cm` (McNemar $p < 10^{-20}$).
  - *LAFAN1*: Pretrained (`4.23M`) val NSE `0.158 ± 0.033`, Success **`43.1 ± 2.0%`**, MPJPE `4.89 cm` vs Scratch (`8.86M`) val NSE `0.236`, Success `24.2%` (below zero-shot `27.5%`!), Small Scratch (`2.23M`) val NSE `0.305`, Success `21.6%` ($p < 10^{-7}$).
- **Hardware-Readiness Ablations (`tab:practice-deploy-ablations`)**:
  - *0 vs 8 sim replicas (HT worn)*: URA `82.1%` vs `81.5%`; ScaleBFM `77.0%` vs `76.3%`; SONIC `86.8%` vs `85.5%`; ScaleBFM backflip `49.0/50` vs `48.0/50`.
  - *Frozen WM on worn HT (ScaleBFM)*: `70.7% -> 65.4%` (degrades).
  - *Estimator drift & noise (Backflip / HT worn)*: Exact `48.0/50 / 83.1%`; Low `48.5/50 / 83.6%`; High `47.5/50 / 82.8%`.
  - *Batch size (WM / imag., backflip final-10)*: `1024/1024 -> 29/30`; `32/16 -> 28/30`; `16/8 -> 29/30`.
- **Reference Forcing without Localization (`tab:practice-forcing`, 30 trials)**:
  - G1 backflip `xy`: `1/10 -> 20/20` (`3.6 cm`); G1 backflip `xyz`: `0/10 -> 20/20` (`4.6 cm`); G1 webster `xyz`: `1/5 -> 10/10` (`5.2 cm`); H1 backflip `xyz`: `1/5 -> 10/10` (`7.8 cm`).

#### Unified WAV vs. Role-Sharing & Separate Networks (`tab:e1`, `tab:sharing`, `tab:zs`)
- **61-Humanoid Zero-Shot Tracking (`tab:e1`, URA vs Separate)**:
  - In-House: **`99.1%`** vs `98.8%` (G-MPKPE `5.5` vs `6.3 cm`, L-MPKPE `3.2` vs `3.5 cm`)
  - LAFAN1: **`74.3%`** vs `66.4%` (+7.9 pts, wins on **56/61 robots**; G-MPKPE `8.3` vs `9.3 cm`, L-MPKPE `4.5` vs `4.8 cm`)
  - AMASS: **`96.8%`** vs `95.5%` (G-MPKPE `6.5` vs `7.3 cm`, L-MPKPE `3.9` vs `4.2 cm`)
  - 100STYLE: **`98.0%`** vs `96.0%` (G-MPKPE `7.9` vs `9.3 cm`, L-MPKPE `4.1` vs `4.4 cm`)
- **Role-Sharing Ablation on G1 (`tab:sharing`, Pretrain Succ @ 1k/3k/10k/30k & 50-trial Backflip Error)**:
  - `WAV (URA)`: **77.5** / 88.4 / 93.7 / **97.0%** | `10.83 -> 7.33 cm` (**-32%**)
  - `WA|V`: 76.4 / 87.1 / 93.1 / 95.9% | `10.74 -> 8.89 cm` (-17%)
  - `WV|A`: 66.1 / 86.4 / 92.5 / 96.1% | `10.91 -> 8.31 cm` (-24%)
  - `W|VA`: 68.9 / 88.9 / 92.5 / 95.8% | `11.85 -> 9.19 cm` (-22%)
  - `W|V|A`: 72.4 / **91.3** / **94.7** / 96.8% | `10.93 -> 7.63 cm` (-30%)
  - `Separate`: 50.6 / 79.6 / 90.7 / 94.7% | —
- **Descriptor Grounding & Stiffness Halving ($K_p \times 0.5$, `tab:zs`)**:
  - Unseen bodies zero-shot: 60 generated (URA) `83.7 / 64.2 / 76.6 / 66.4%`; 37 commercial (URA-HO) `58.6 / 20.9 / 41.3 / 32.9%` (In-House / LAFAN1 / AMASS / 100STYLE).
  - Descriptor intervention (8 probes, In-House): own **`96.5%`** $\to$ another robot's `30.2%` $\to$ zeroed `0.8%`.
  - $K_p \times 0.5$ nominal vs updated $\kappa_r$: URA jumps `57.5 -> 77.0%` (In-House), `8.8 -> 29.5%` (LAFAN1), `40.0 -> 73.8%` (AMASS), `31.5 -> 69.5%` (100STYLE); `Separate` collapses `42.2 -> 9.5%` on AMASS!

#### Agile Skills, Payloads & Unseen Bodies (`tab:practice-seeds`, `tab:practice-unseen`)
- **7 Initially Failing Aerial Flips (50 trials, 3 seeds, First 5 $\to$ Final 10)**:
  - G1 backflip `0/15 -> 30/30`; G1 webster `0/15 -> 30/30`; G1 360° flip `0/15 -> 26/30`; H1 backflip `0/15 -> 30/30`; PM01 backflip `2/15 -> 29/30`; ET1 backflip `0/15 -> 30/30`; ET1 webster `0/15 -> 22/30`.
- **Unmodeled Payloads on G1**: Dance + hand payload `4/5 -> 10/10` (`49/50`); Jog + 15 kg torso `1/5 -> 10/10` (`14/15` in trials 16–30). Zero-shot backpack (`tab:payload-zeroshot`, /75 LAFAN1): `+3.45 kg` URA **45** vs ScaleBFM 42 vs SuperMimic 16; `+7 kg` URA **42** vs ScaleBFM 41 vs SuperMimic 9.
- **Unseen Commercial Humanoids (URA-HO, 1 failing motion, 30 trials ~10 min, `tab:practice-unseen`)**:
  - 7-robot mean (adapted ctx): `27.1/30` trials; In-House `20.9 -> 54.9%`, LAFAN1 `1.9 -> 11.8%`, AMASS+100STYLE `8.7 -> 32.7%` (vs frozen ctx: `24.3/30`, `50.0%`, `7.3%`, `21.4%`).
  - Unseen heavy families under dynamics shift (3 seeds, First 5 $\to$ Final 10): Fourier N1 jog `0/15 -> 26/30`; Walker TK2 Pro retreat `9/15 -> 29/30` (`9.6 cm`), jog `10/15 -> 27/30` (`15.8 cm`); PAL TALOS retreat `3/15 -> 26/30` (`10.9 cm`); TALOS/Atlas jog `3–8/30` (failure mode / heavy-body limit).

#### Comparison with HumanoidNDM (`app:ndm`: `tab:ndm-ht`, `tab:ndm-mbpf`, `tab:ndm-wm`, `tab:ndm-grad`)
- **On Generalist Trackers (HumanTracker worn joints, `tab:ndm-ht`)**:
  - ScaleBFM: zero-shot `70.7% / 86.1 cm` | NDM `69.6% / 89.7 cm` | NDM native `63.0% / 128.7 cm` | **URA `83.6% / 56.9 cm`**.
  - SONIC: zero-shot `72.5% / 119.1 cm` | NDM `42.5% / 194.2 cm` | **URA `86.8% / 78.7 cm`**.
- **Inside HumanoidNDM's 15-Task Single-Motion G1 Benchmark (`tab:ndm-mbpf`)**:
  - Initial: Succ `93.3%`, MPJPE `2.23 cm`, G-MPJPE `14.3 cm`, J.MAE `0.056 rad`.
  - HumanoidNDM: Succ `94.8%`, MPJPE `1.41 cm`, G-MPJPE `18.9 cm` *(worse global drift!)*, J.MAE `0.048 rad`.
  - URA: Succ **`98.5%`**, MPJPE `1.34 cm`, G-MPJPE **`8.6 cm`**, J.MAE `0.053 rad`.
  - URA + NDM loss: Succ **`98.5%`**, MPJPE **`0.91 cm`**, G-MPJPE `9.1 cm`, J.MAE **`0.039 rad`** (beats NDM on every native metric too: `-28.1% / -34.5% / -56.2% / -22.9%`).
- **World-Model Prediction NSE on 1,799 Held-Out Worn HT Motions (`tab:ndm-wm`)**:
  - Horizon $k = 1 / 8 / 32 / 64 / 128$ (200 train motions):
    - NDM (scratch): `0.022 / 0.127 / 0.372 / 0.556 / 0.87`
    - WAV (zero-shot): `0.023 / 0.164 / 0.523 / 2.25 / 13.9`
    - WAV (calibrated): **`0.010 / 0.058 / 0.228`** `/ 0.693 / 11.2`
  - Sample efficiency at $k=32$ ($1 / 10 / 50 / 200$ train motions):
    - NDM (scratch): `4.16 / 0.693 / 0.509 / 0.372`
    - WAV (calibrated): **`0.422 / 0.283 / 0.293 / 0.228`** (**10× lower error** with 1 motion!).
- **Policy-Gradient Quality (`tab:ndm-grad`, ScaleBFM worn joints)**:
  - **URA (32 + value) in WAV**: SNR **`0.99 ± 0.44`**, Cos **`0.75 ± 0.04`**, $\Delta$ body **`-2.3 ± 0.6 mm`**, $\Delta$ joint **`-3.7 ± 0.8 mrad`**.
  - NDM (32) in WAV: SNR `0.64`, Cos `0.64`, $\Delta$ body `-1.1 mm`, $\Delta$ joint `-2.1 mrad`.
  - NDM (64–128) in WAV: SNR `0.00`, Cos `-0.01`, $\Delta$ body `+2.0 mm`, $\Delta$ joint `+2.4 mrad`.
  - NDM (64–128) in NDM: SNR `-0.01`, Cos `0.03`, $\Delta$ body `+0.1 mm`, $\Delta$ joint `-0.8 mrad`.

---

## 9. Summary of `[Not specified in paper]` Items & Recommended Implementation Defaults

| Item | Paper Status | Recommended Engineering Default for Reproduction |
|---|---|---|
| Optimizer type & $\beta$, weight decay | `[Not specified in paper]` | `AdamW(betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)` (no wd on RMSNorm/bias) |
| `MLP_slot` & global morph token projection | `[Not specified in paper]` | `MLP_slot`: `23 -> 256 -> 256` (SiLU) + RMSNorm; Global `M` & `M_act`: `265 -> 256 -> 4*256` (SiLU) |
| Reference token count $N_R$ in $R$ | `[Not specified in paper]` | 6 tokens (1 per reference frame in $\{0,1,2,3,4,u\}$) + 4 policy-side morph tokens = 10 tokens in $R$ |
| Exact dynamics delta vector & $e(\hat{s}, s)$ component weights | `[Not specified in paper]` | Predict 74-D delta $(\Delta q_{31}, \Delta \dot{q}_{31}, \Delta v_3, \Delta \omega_3, \Delta z_1, \Delta p_{xy,2}, \Delta \text{rotvec}_3)$ via Linear(`256 -> 74`); size-normalize pos/vel by $r$ and standardize per component variance |
| Value Head MLP layer widths (total 0.9M) | `[Not specified in paper]` | 3-layer MLP `d_in -> 512 -> 512 -> 512 -> 1` with SiLU + RMSNorm |
| Differentiable termination $d_t$ temperature | `[Not specified in paper]` | Smooth sigmoid $d_t = \sigma((\max_b \|p_b - p_{b,\text{ref}}\| - 0.5 r) / 0.03 r)$ |
| Gaussian reward kernel exact factor | `[Not specified in paper]` | $\exp(-\|x - x_{\text{ref}}\|^2 / \sigma^2)$ (or $2\sigma^2$ — verify match to 97% saturation at 2.23 cm w/ $\sigma=0.3\text{ m}$: $\exp(-(0.0223/0.3)^2) = 0.9945$, $\exp(-0.0223/0.3) = 0.928$, $\exp(-(0.0223)^2 / (0.3^2)) \approx 0.99$; with 14 bodies RMSE ~5 cm $\to \exp(-(0.05/0.3)^2) = 0.973$ — **exact match to 97% in `app:ndm`!**) |
| External tracker BC anchor coefficient $\alpha_{\mathrm{BC}}$ | `[Not specified in paper]` | $\alpha_{\mathrm{BC}} \in [0.1, 1.0]$ on action MSE (radians$^2$) on imagined steps; freeze external tracker obs normalizer |
| Agile skill exploration noise std | `[Not specified in paper]` | $\sigma_{\text{expl}} = 0.03\text{--}0.05\text{ rad}$ during rollout collection; `0.0` during evaluation |
| Target critic EMA / update frequency | `[Not specified in paper]` | Stop-grad TD($\lambda=0.95$) targets with EMA target critic $\tau = 0.01$ (or direct 1-step lag target) |
| Replay buffer size & sampling during adaptation | `[Not specified in paper]` | Retain all target-robot transitions (15k–30k steps easily fit in memory), uniform window sampling over valid episodes |
