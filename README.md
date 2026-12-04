# AA583 spacecraft rendezvous: LQR, CLF, and reinforcement learning

This guide is for Group 6 teammates who know the controls problem but may be
new to Python, Gymnasium, or Stable Baselines3. It explains what runs today,
how the pieces fit together, how to run experiments, and what remains.

Reference: Harry Holt and Roberto Armellin, **Reinforcement Learning Enhanced
LQR and Control Lyapunov Functions for Spacecraft Proximity Operations**,
IEEE Transactions on Robotics, vol. 41, pp. 5117-5129, 2025.
[Paper DOI](https://doi.org/10.1109/TRO.2025.3600160).

This is our reconstruction. A working pipeline is the starting point;
reproducing the paper's results still requires tuned baselines, controller
extensions, and experiments.

## Start here

- **Just want to run it?** See [Setup and first run](#setup-and-first-run).
- **Explaining RL?** See [The idea in plain language](#the-idea-in-plain-language)
  and [How PPO training works](#how-ppo-training-works).
- **Taking a coding task?** See [File guide](#file-guide) and
  [What still needs to be done](#what-still-needs-to-be-done).
- **Using MATLAB and manually shaped weights?** See
  [MATLAB comparison](#matlab-comparison).
- **Making figures?** See [Evaluation and a fair comparison](#evaluation-and-a-fair-comparison)
  and [Reading the output files](#reading-the-output-files).
- **Matching the paper?** See [Paper settings and our implementation choices](#paper-settings-and-our-implementation-choices).

## Current status

Code and saved-run review: **December 3, 2026**. MATLAB simulation, policy
export, manual weights, and matched nine-output controllers are implemented.

| Part | What exists now | What that establishes |
| --- | --- | --- |
| Simulation | Linear CWH dynamics, bounded thrust, mass loss, delta-v, RK45 | We can simulate attempted rendezvous |
| Fixed controllers | LQR and LQR-reference CLF; original minimum-effort CLF retained | Q/R have not been PSO-tuned |
| RL controllers | RL-LQR, LQR-reference RL-CLF, direct-vector RL-only | Policies can interact with all three interfaces |
| PPO pipeline | Training, separate validation environment, model/settings saving | We can train and reload policies |
| Evaluation | Seeded cases, success metrics, CSV/JSON files, plots | We can inspect experiments |
| Numerical tests | All 23 Python tests pass | The specific numerical checks pass |
| SB3 checks | All five modes pass | Their interfaces are compatible with SB3 |
| Training smoke test | Saved 100-interaction run | Training, saving, loading, evaluation were exercised |
| Full learning study | Still needed | No established improvement over tuned baselines yet |
| PSO / nongreedy control | Still needed | These paper comparisons are not implemented |
| MATLAB comparison | Implemented with numerical and Python parity checks | Linear CWH simulation in both languages |
| Nonlinear validation | Still needed | Keplerian-model validation is not implemented |

The new Q/R-only smoke runs are `runs/20261203_134727_488563_rl_lqr_seed0`
and `runs/20261203_134727_488563_rl_clf_seed0`. Each records 100 actual
interactions and `smoke_test: true`. The older eleven-output compatibility
run is `runs/20261129_223056_589068_rl_lqr_seed0`.
Success in a few smoke evaluations does not establish a learning benefit:
a lightly trained policy can already act through a useful classical controller.

The December 3 CLF update changes new runs to `clf_form="lqr_reference"`.
It projects a bounded LQR reference onto the intersection of the decrease
halfspace and thrust ball. When that intersection is empty, it applies the
command giving the greatest available decrease and logs infeasibility.
The fixed updated CLF docked in 37/37 checked cases without numerical errors;
the original minimum-effort CLF docked in 0/6 validation cases. These are
transfer checks, not an unconditional stability guarantee. Full records are
in `results/clf_update_20261203/review.json`. No PSO was added.

## MATLAB comparison

For the smaller two-file version, open `matlab_compact/run_comparison.m`.
It includes the six final 40,000-step policies and thirty saved common test
cases. See `matlab_compact/README.md`. The modular version below is retained.

The implemented course workflow is **train in Python, export the actor, then
compare controllers in MATLAB**. PSO is optional and is not required here.
See `matlab/README.md` for the short MATLAB guide.

In MATLAB:

```matlab
addpath('C:/UW/aa_583/spacecraft_rl/matlab')
run_demo
```

The default demonstration includes fixed LQR, fixed LQR-reference CLF, and
the supplied Q/R-only RL-LQR/RL-CLF smoke policies. These policies have only
100 training interactions each. Labels identify them as smoke checks, not
learning results. `run_demo` saves plots, every case's trajectory, and metrics.

For the course experiment, use `configs/course_comparison.json`. It selects:

- Nine policy actions: six Q and three R multipliers.
- Fixed throttle 0.5 and CLF decay `1e-4 /s`.
- The same smoothed direction law for fixed and learned LQR.
- The same LQR-reference formulation for newly trained fixed/learned CLF.

For CLF, throttle 0.5 sets the LQR reference magnitude. A correction may use
up to the full physical thrust limit. The old minimum-effort formulation is
available with `clf_form="minimum_effort"`.

Manual Q/R multipliers are configurable in both languages. In MATLAB, edit
`spacecraft_config.m`. With a policy export, its settings define the shared
physical task and fixed throttle/decay; the manual Q/R come from the MATLAB
configuration. Tune on validation cases and freeze the baseline for testing.
A Lyapunov equation analyzes the resulting controller; it does not select
mission-optimal Q/R automatically.

Train and export from PowerShell inside `spacecraft_rl`:

```powershell
.\.venv\Scripts\python.exe -m spacecraft_rl.train --mode rl_lqr --config configs\course_comparison.json --steps 4000 --seed 0
.\.venv\Scripts\python.exe -m spacecraft_rl.export_matlab --run 'runs\PASTE_RUN_DIRECTORY_HERE' --output 'matlab\exports\policy.mat'
```

Use the exact run folder printed by training. `--checkpoint best` exports
its validation-best model when available. Use separate output filenames to
retain both RL-LQR and RL-CLF exports.

Before comparing a new export in MATLAB:

```matlab
check_matlab
check_python_parity('exports/policy.mat')
```

The parity check compares observations, actor predictions, Q/R, K/P,
accelerations, derivatives, and a two-decision controlled trajectory. MATLAB
implements the forward pass as matrix/ReLU operations and has equation-solver
fallbacks; no Python connection, Simulink, ONNX conversion, or deep learning
import is required. It queries the actor from the current state at each
policy interval rather than replaying a recorded thrust history.

Old `starter.json` runs remain compatible: their eleven-output policies can
also learn auxiliary parameters. They are distinct from the new Q/R-only
comparison. `evaluate.py` still loads the final Python model; the MATLAB
exporter can explicitly select final or validation-best.
Saved runs/exports without a `clf_form` field retain `minimum_effort` when
loaded through evaluation/export tools. Existing files are not rewritten.
Train a fresh RL-CLF model to evaluate the new controller; changing an old
model's control law would invalidate a comparison with its original training.

## The idea in plain language

We want the chaser to reach the target with small position and velocity
errors while respecting limited thrust. We study two objectives separately:
**arrive sooner**, or **use less fuel**, measured by delta-v.

LQR supplies feedback based on relative state. Q and R determine the relative
penalties on state error and control effort. The CLF formulation restricts
control using a Lyapunov decrease condition. RL learns which controller
parameters to choose from the current situation.

For RL-LQR and RL-CLF, the network selects parameters for an analytical
controller. In RL-only, it selects thrust directly.

```text
Relative position, velocity, and mass
                 |
                 v
       PPO actor neural network
                 |
                 v
   Normalized action vector in [-1, 1]
                 |
                 v
 Decode Q/R weights, decay, and/or throttle
                 |
                 v
 LQR / CLF computes bounded acceleration
                 |
                 v
 RK45 advances spacecraft state and mass
                 |
                 v
 New observation, reward, episode status
                 |
                 +---------> repeat until episode ends
```

During training, PPO collects interactions and updates actor and critic.
During evaluation, network weights stay fixed while the spacecraft state
and selected actions change.

| Component | Responsibility |
| --- | --- |
| NumPy | Vectors, matrices, numerical operations |
| SciPy | Riccati/Lyapunov solvers and RK45 integration |
| Gymnasium | Standard `reset()` / `step()` interface around our simulator |
| Stable Baselines3 (SB3) | PPO, rollouts, callbacks, model saving/loading |
| PyTorch | Neural networks and gradients used by PPO |
| Matplotlib | Saved figures |
| Our code | Dynamics, controllers, scaling, rewards, experiment rules |

There is no required offline dataset: the simulator generates trajectories
for learning. PPO does not differentiate through the orbital equations or
Riccati solver here. MATLAB is not required to run this Python pipeline.

## Setup and first run

### Run from VS Code

Open `src/spacecraft_rl/train.py`, select the project's `.venv` Python
interpreter, and click **Run Python File**. It now runs directly without
terminal arguments. The editable defaults near the top select RL-LQR,
40000 interactions, seed 2, and `configs/course_comparison.json`.
Change `DEFAULT_MODE` to `"rl_clf"` for the CLF run. Outputs always go into
this project's `runs` directory regardless of VS Code's current folder.
Command-line arguments below remain available and override those defaults.

### 1. Open the folder

Commands use **Windows PowerShell**, inside `spacecraft_rl`. On this computer:

```powershell
Set-Location 'C:\UW\aa_583\spacecraft_rl'
```

Teammates should substitute their own project path. Keep `src`, `configs`,
`tests`, and `pyproject.toml` together.

### 2. Install once

**If the existing `.venv` works, skip installation.** For a new checkout/copy,
Python 3.12 is the locally checked version. Package metadata allows Python
3.10+, subject to dependency availability.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

- `.venv` isolates project dependencies; create it locally on each computer.
- `-e` means edits under `src` take effect without reinstalling.
- `[dev]` includes pytest. CPU PyTorch is sufficient; training uses CPU.
- Activation is optional. Full Python paths avoid activation-policy issues.

`requirements-tested.txt` records checked versions, not universal wheel
availability. Its PyTorch `+cpu` build needs the CPU index above. Each run
also saves main dependency versions.

### 3. Run checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m spacecraft_rl.check
```

Expected for current code:

```text
23 passed
PASS: clf
PASS: lqr
PASS: rl_clf
PASS: rl_lqr
PASS: rl_only
```

These verify specific numerical behavior and interface compatibility, not
learned guidance quality or stability for every state.

### 4. Simulate fixed controllers

```powershell
.\.venv\Scripts\python.exe -m spacecraft_rl.demo --controller lqr --nominal
.\.venv\Scripts\python.exe -m spacecraft_rl.demo --controller clf --nominal
```

`--nominal` uses the configured initial state exactly. Otherwise position
is randomized within its configured bounds. The terminal prints metrics
and a new directory under `results`. Inspect its `trajectory.png` and
`metrics.json`: did it reach the target or end at the deadline?

### 5. Check training, saving, and loading

```powershell
.\.venv\Scripts\python.exe -m spacecraft_rl.train --config configs\course_comparison.json --smoke --steps 100 --seed 0
```

Default mode is RL-LQR. Smoke mode uses 50-interaction rollouts, batch size
50, one epoch, and no periodic validation. It retains the configured physical
task/horizon. This is a software check, not final training.

Replace `PASTE_RUN_DIRECTORY_HERE` with the exact directory printed by training:

```powershell
$runPath = 'runs\PASTE_RUN_DIRECTORY_HERE'
.\.venv\Scripts\python.exe -m spacecraft_rl.evaluate --run $runPath --episodes 5 --seed 50000
```

The placeholder is not an existing folder. Pass the run folder rather than
`model.zip`. Completion with CSV/PNG/JSON files checks the full pipeline.

## File guide

```text
spacecraft_rl/
  README.md                     Team guide and remaining work
  pyproject.toml                Package and dependency ranges
  requirements-tested.txt       Checked dependency snapshot
  configs/
    course_comparison.json      Nine-output Q/R-only comparison
    starter.json                Legacy eleven-output experiment
  src/spacecraft_rl/
    config.py                   Physical/environment defaults
    dynamics.py                 CWH matrices, mass rate, delta-v rate
    controllers.py              Action decoding, LQR, CLF, thrust bounds
    rewards.py                  Rendezvous error and terminal rewards
    environment.py              Simulation state and Gymnasium reset/step
    experiments.py              Config loading, recording, CSV, plots
    check.py                    SB3 checks for all controller modes
    demo.py                     One baseline or untrained-policy run
    train.py                    PPO training, validation, saving
    evaluate.py                 Deterministic multi-case evaluation
    export_matlab.py            Actor/settings export and Python reference cases
  matlab/                       MATLAB simulation, comparison, and short README
  tests/
    test_physics_and_control.py  Physics, matrices, thrust, CLF checks
    test_environment.py         Seeds, success, horizon, rewards, actions
  runs/                         Generated models/training records
  results/                      Generated evaluations/figures
```

Read `config.py -> dynamics.py -> controllers.py -> environment.py` for the
controls. Read `train.py -> evaluate.py -> experiments.py` for experiments.

| Change needed | Start here |
| --- | --- |
| Orbit, thrust, initial conditions, horizon, scales | Copied JSON config; valid fields in `config.py` |
| Network/PPO settings | JSON `ppo` section |
| Equations or mass loss | `dynamics.py` |
| Q/R mapping or control law | `controllers.py` |
| Success/reward | `rewards.py` |
| Observation/episode ending | `environment.py` |
| Saved metrics/figures | `experiments.py` |
| Checkpoint/evaluation protocol | `evaluate.py`, `train.py` |

`runs` and `results` are relative to the terminal's current folder. Report
and slide sources remain in the parent workspace's `output/latex`.

## Physics, states, and timing

The target follows a circular orbit; chaser relative motion uses linear
Clohessy-Wiltshire-Hill equations:

```text
x_dot = A x + B u
x = [x, y, z, vx, vy, vz]
u = acceleration in the relative coordinate frame
```

The integrated vector is `[x, y, z, vx, vy, vz, mass, accumulated_delta_v]`.
Physics uses **meters, seconds, kilograms, and newtons**. Match matrix signs
and state order in `dynamics.py` for an independent MATLAB comparison.

| Quantity | Default |
| --- | --- |
| Gravitational parameter | `3.986e14 m^3/s^2` |
| Target orbital radius | `6,871,000 m` |
| Initial mass | `30 kg` |
| Maximum thrust | `0.0025 N` = `2.5 mN` |
| Specific impulse | `3300 s` |
| Initial position / velocity | `[500,-500,0] m` / `[1,-1,0] m/s` |
| Position randomization | Independent uniform `+/-[40,100,0] m` |
| Velocity randomization | None |
| Maximum duration | 10 orbital revolutions |

Default cases stay in-plane; out-of-plane robustness needs more cases.
Acceleration is bounded by `thrust/current_mass`. Actual thrust determines
mass loss; integrated acceleration magnitude gives delta-v. Delta-v is saved
in **m/s**; multiply by 1000 for paper tables in **mm/s**.

Three meanings of a step:

1. **Policy decision:** parameters selected every 0.25 revolutions for
   RL-LQR/RL-CLF; direct RL-only uses 0.05 revolutions.
2. **Physics step:** RK45 takes smaller internal steps. Feedback acceleration
   is recomputed from the current integrated state inside the solver.
3. **PPO update:** networks update after collecting `n_steps` interactions.

`--steps 4000` requests policy interactions, not episodes or RK45 steps.
PPO completes whole rollouts, so actual count can exceed the request; read
`training_summary.json`. A failed 10-revolution RL-LQR episode ordinarily
has 40 decisions; a 200-interaction rollout spans about five such episodes.

## Observations, actions, and controllers

### Network inputs

Default `paper7` observation:

```text
[x/1000, y/1000, z/1000, vx/1, vy/1, vz/1, mass/initial_mass]
```

These are numbers, not images. Scaling is explicit; we do not use learned
running observation normalization. Optional `markov9` adds remaining-time
fraction and `log(1 + running_best_error/100)`. These supply information used
by the deadline/failure reward but absent from `paper7`. This is an
experimental departure from the paper. Retrain to change input dimensions.

### Action decoding

The course configuration uses nine Q/R actions in `[-1,1]`. Legacy runs
with `learn_auxiliary_parameters=true` use eleven, adding the last two rows:

| Python indices | Meaning | Mapping |
| --- | --- | --- |
| `action[0:6]` | Six diagonal Q multipliers | Logarithmic, `0.01` to `100` |
| `action[6:9]` | Three diagonal R multipliers | Logarithmic, `0.01` to `100` |
| `action[9]` | CLF decay lambda | Logarithmic, `1e-6` to `1e-2` per second |
| `action[10]` | Throttle | Linear `(action+1)/2`, from 0 to 1 |

Logarithmic decoding:

```text
multiplier = 10 ** (low + (action+1)/2 * (high-low))
```

A Q/R action of `-1`, `0`, `1` gives `0.01`, `1`, `100`. Negative normalized
actions do not make Q/R negative. Only diagonal weights are learned.

```text
Q = diag(q_multipliers / state_scale**2)
R = diag(r_multipliers / acceleration_scale**2)
acceleration_scale = thrust / initial_mass
```

Q penalizes state error; R penalizes acceleration effort. These scales/bounds
are our reconstruction choices. Action bounds, thrust saturation, and PPO
`clip_range` are separate mechanisms.

| Mode | Parameter selection | Control |
| --- | --- | --- |
| `lqr` | Configurable fixed Q/R; action ignored | Configured clipped or matched direction law |
| `clf` | Configurable fixed Q/R and decay | LQR-reference CLF by default, thrust limited |
| `rl_lqr` | Learned Q/R; optional learned throttle in legacy mode | Smoothed normalized LQR direction |
| `rl_clf` | Learned Q/R; optional learned decay/throttle | Same configured CLF formulation as fixed control |
| `rl_only` | Three direction components and throttle | Direct thrust in CWH coordinates |

The eleven-action interface has unused lambda in RL-LQR. Its throttle
action sets the reference magnitude for LQR-reference RL-CLF, but is unused
by minimum-effort RL-CLF. The course configuration has nine Q/R actions and
holds both auxiliary settings fixed.

With the old default clipped form, fixed `lqr` and `rl_lqr` are different
laws. The course configuration sets `fixed_lqr_form="direction"`; with
identical Q/R, fixed auxiliary settings, and zero learned actions, the
paired controllers agree. Existing tests check this equivalence. `demo --controller rl_lqr` uses zero actions unless
`--random-policy` is supplied; it does not load a trained model. Use
`evaluate --run` for that. Our direct RL-only coordinates differ from the
paper's RTN baseline, which remains to be implemented.

### LQR to CLF

`solve_lqr_and_clf()` computes:

```text
1. Riccati solution S.
2. K = R^-1 B^T S; Ac = A - B K.
3. Lyapunov solution: Ac^T P + P Ac = -Q.
4. V(x) = x^T P x.
```

S and P are separate matrix solves in this code. The default CLF seeks the
control closest to the same smoothed LQR reference used by RL-LQR:

```text
minimize ||u - u_reference||^2
2 x^T P (A x + B u) + lambda x^T P x <= 0
||u|| <= thrust/mass
```

If the reference is admissible, it is unchanged. Otherwise an analytical
projection enforces both constraints together; clipping a halfspace-only
correction can lose feasibility. This implements the paper's minimum-LQR
objective with a bounded geometric projection and our smoothed reference.

Define `g = 2 B^T P x`, `b = 2 x^T P A x + lambda V`. A command exists exactly
when `b - (thrust/mass)*||g|| <= 0`. If infeasible, use full available thrust
opposite `g`; if `g=0`, retain the reference since control cannot affect this
derivative. This fallback minimizes the violation and does not establish
the requested exponential decrease. Diagnostics distinguish infeasibility
from a failure to satisfy a feasible constraint.

Set `clf_form="minimum_effort"` to retain the original minimum-acceleration
controller, which can coast when zero thrust meets the decrease condition.
Neither formulation selects mission-optimal Q/R automatically. PSO remains
unimplemented; weights and the fixed decay remain unchanged in this update.

P stays fixed within an interval but can change at the next RL decision.
Frozen-P diagnostics omit this change and the `x^T P_dot x` term in a
continuously varying formulation. Negative sampled residuals are not a proof
across intervals or an unconditional guarantee under insufficient thrust.

## Success, rewards, and episode endings

Success uses the combined ellipsoid:

```text
d = ||position||^2/(1 m)^2 + ||velocity||^2/(0.001 m/s)^2
success when d <= 1
```

Individually meeting both tolerances is not sufficient if squared normalized
errors still sum above one. RK45 detects entry inside a policy interval.

Nonterminal reward is zero. At episode end:

| Outcome | Reward |
| --- | --- |
| Successful time objective | `configured_horizon_revolutions - elapsed_revolutions` |
| Successful fuel objective | `100/accumulated_delta_v_m_s` |
| Failure | `-10*log(1 + best_normalized_error/100)` |

The horizon defaults to 10 revolutions. Best error is the minimum over
accepted integration samples; approaching the target matters even if the
transfer fails. Natural log and sampling of best approach are explicit
implementation choices. A positive delta-v floor avoids division by zero
for an initially-docked case.

Success, deadline, or minimum mass ends an episode. Numerical integration
failures raise errors. The deadline carries a terminal failure reward and
returns `terminated=True`; `truncated` is currently false and is reserved
for an external interruption.

Unwrapped Gymnasium interaction:

```python
obs, info = env.reset(seed=0)
action, _ = model.predict(obs, deterministic=True)
obs, reward, terminated, truncated, info = env.step(action)
```

Reset before starting and after an episode ends. SB3 vectorized wrappers
have a different return interface; do not mix their four-return examples
with this five-return API.

## How PPO training works

### Actor and critic

Separate actor and critic multilayer perceptrons each use **four hidden
layers of 64 ReLU units** by default:

```text
                        7 scaled inputs
                       /               \
          Actor: 64-64-64-64       Critic: 64-64-64-64
                   |                       |
          9 action means          1 expected-return value
          (11 legacy, 4 RL-only)
```

Training samples Gaussian actions around actor means. Initial standard
deviation is 0.1; log standard deviations are learned. SB3 clips actions to
bounds in this configuration; no tanh output layer is added. Deterministic
evaluation uses means with bounds enforced. `ent_coef=0` does not turn off
stochastic sampling.

**The critic's expected return is not the analytical Lyapunov function
`V(x)=x^T P x`.** It helps training, while the CLF constrains control.

Training cycle:

1. Reset to a sampled initial condition.
2. Observe state, sample action, decode it, integrate controlled motion.
3. Store observation/action/reward/status; reset on episode end.
4. Continue until a rollout has `n_steps` interactions.
5. Estimate how much better/worse sampled actions performed than expected,
   using rewards and critic predictions.
6. Update actor/critic with minibatches for `n_epochs` passes.
7. Collect fresh experience with the updated policy.

PPO's clipped objective limits incentives for large policy changes. The
controller, rather than PPO clipping, enforces physical bounds/CLF choices.

### Starter settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `hidden_layers`, `width` | 4, 64 | Actor/critic hidden network shape |
| `n_steps` | 200 | Interactions per rollout; one environment here |
| `batch_size` | 50 | Samples per optimizer minibatch |
| `n_epochs` | 10 | Passes through a rollout per update |
| `learning_rate` | 0.0003 initially | Update size, linearly reduced to zero |
| `clip_range` | 0.2 initially | PPO objective clipping, linearly reduced to zero |
| `gamma` | 1.0 | No future-return discount over this finite task |
| `gae_lambda` | 0.95 | Advantage setting, distinct from CLF lambda |
| `ent_coef` | 0.0 | Entropy-term weight |
| `initial_std` | 0.1 | Initial action sampling standard deviation |
| `eval_freq`, `eval_episodes` | 2000, 5 | Validation frequency and case count |

The code sets `log_std_init=log(0.1)`, not `0.1`. `n_steps` must be divisible
by `batch_size` in the current script. Omitted JSON fields use defaults from
`config.py` / `experiments.py`.

### Training commands

```powershell
.\.venv\Scripts\python.exe -m spacecraft_rl.train --mode rl_lqr --config configs\course_comparison.json --steps 4000 --seed 0
```

Other supported modes:

```powershell
.\.venv\Scripts\python.exe -m spacecraft_rl.train --mode rl_clf --config configs\course_comparison.json --steps 4000 --seed 0
.\.venv\Scripts\python.exe -m spacecraft_rl.train --mode rl_only --config configs\course_comparison.json --steps 4000 --seed 0
```

These are separate experiments; use smoke mode to check installation.
4000 interactions is an initial experiment; the paper reports millions.
Measure local throughput before committing to that budget. No current CLI
option resumes training, selects GPU, or launches a multi-seed sweep.
Repeat separate seeds such as 0, 1, 2 and retain each run/settings folder.

Copy configs to change objectives without losing the starter reference:

```powershell
Copy-Item -LiteralPath 'configs\course_comparison.json' -Destination 'configs\fuel.json'
```

Edit `environment.objective` to `"fuel"`, then train:

```powershell
.\.venv\Scripts\python.exe -m spacecraft_rl.train --mode rl_lqr --config configs\fuel.json --steps 4000 --seed 0
```

Other experiments can change `ppo.hidden_layers` to 6/8 or
`environment.observation_mode` to `"markov9"` in a separate config. Change
one factor at a time; retrain after changing inputs or reward objectives.

### Training progress and validation

`ep_rew_mean` is recent training return, not final-test success rate. Episode
length counts decisions. `approx_kl` / `clip_fraction` describe PPO updates,
not CLF feasibility. Monitor CSV records return, length, success, time, delta-v.

Periodic validation uses a separate environment with deterministic actions.
Its generator starts at `10000 + training_seed` and advances on later resets.
`EvalCallback` saves the best policy by mean validation reward. Reserve
separate final-test seeds below.

## Evaluation and a fair comparison

Fixed baselines:

```powershell
.\.venv\Scripts\python.exe -m spacecraft_rl.evaluate --controller lqr --config configs\course_comparison.json --episodes 20 --seed 50000
.\.venv\Scripts\python.exe -m spacecraft_rl.evaluate --controller clf --config configs\course_comparison.json --episodes 20 --seed 50000
```

Saved policy, using the exact directory printed by training:

```powershell
$runPath = 'runs\PASTE_RUN_DIRECTORY_HERE'
.\.venv\Scripts\python.exe -m spacecraft_rl.evaluate --run $runPath --episodes 20 --seed 50000
```

Seeds `50000` to `50019` pair cases across controllers when initial-state
settings match. Keep physics, thrust, horizon, tolerances, and objective
consistent. Give baselines the fuel config when comparing fuel-trained models.

Saved policies use their own run's `settings.json`. Combining `--run` with
`--config` is rejected. Editing a config after training does not alter the
saved policy's evaluation environment.

Evaluation and MATLAB export load network weights without deserializing the
saved learning-rate/clipping functions, which can be incompatible across
Python versions. This does not change policy weights or deterministic
predictions. The inference loader is not for resuming training.

**Checkpoint limitation:** `evaluate --run` loads final `model.zip`, not
`best/best_model.zip`. There is no checkpoint-selection argument yet.
Decide/document the comparison rule before comparing methods.

Report success over **all attempts** first, then time/delta-v among successful
cases with the count of successes. A failed transfer should not appear
efficient merely because it stopped before reaching the target.

| Metric | Output |
| --- | --- |
| Success rate, successful-case mean time/delta-v | `summary.json` |
| Every case's success, reason, return, time, delta-v, final errors | `episodes.csv` |
| Mean per-interval sampled CLF violation fractions | `episodes.csv`, CLF modes |
| Accepted-sample CLF infeasibility and violation fractions | `episodes.csv`, CLF modes |
| State/mass/delta-v, V, residual, feasibility, fallback | First case's `trajectory.csv` |

`clf_violation_fraction_mean` averages per-interval sample fractions.
`clf_infeasible_sample_fraction` and `clf_violation_sample_fraction` count
accepted samples across the whole episode, including both sides of decision
boundaries. None is time weighted. CLF training monitor CSVs also record the
two whole-episode fractions. Samples and plots are diagnostics, not a proof.

Compare fixed LQR, fixed LQR-reference CLF, RL-LQR, and LQR-reference RL-CLF
on common held-out cases and multiple training seeds. Document and assess
the manual baseline tuning before attributing gains to RL. PSO can strengthen
this comparison later, but is optional for the proposed scope. Keep model
selection validation separate from final testing.

## Reading the output files

```text
runs/<timestamp>_rl_lqr_seed0/
  settings.json          Environment/PPO, versions, seed, request
  train.monitor.csv      Episode training records
  model.zip              Final SB3 model
  training_summary.json  Actual interactions; smoke flag
  best/best_model.zip    Best validation policy, if validation ran
  evaluation/evaluations.npz  Validation history, if validation ran
```

Smoke runs have no validation files; short normal runs may not reach a
validation interval. Interrupted runs may have settings/logs but no completed
model/summary. Check completion files before evaluation.

```text
results/<timestamp>_evaluation_rl_lqr/
  summary.json           Aggregate success and successful-case means
  episodes.csv           Metrics for every attempt
  trajectory.csv         First case's accepted integration samples
  trajectory.png         First case's four-panel figure
  environment.json       Physical/task settings used
```

Only the **first** case gets a trajectory and figure; all get metrics. Demos
use `metrics.json` for their single case. CSVs can be read in Excel/MATLAB.

Trajectory columns:

```text
time_s, time_revolutions, x_m, y_m, z_m, vx_m_s, vy_m_s, vz_m_s,
mass_kg, delta_v_m_s, distance_m, speed_m_s, reward, V_frozen_P,
clf_residual_frozen_P, clf_min_residual_frozen_P, clf_feasible,
clf_condition_satisfied, clf_fallback_active
```

Python trajectory CSVs do not yet save actions, decoded Q/R, lambda,
throttle, P, or thrust. MATLAB now saves these histories in its per-case
CSV/MAT outputs; see `matlab/README.md`. Python's automatic multi-run
comparison and learning-curve plots remain to be added, as does direct
source-checkpoint identification in Python evaluation metadata.

## What still needs to be done

### 1. Choose and document the manual baseline

Configuration and controller support are implemented. Explore a small set
of relative position, velocity, and input penalties using validation cases.
Record every candidate, explain the selection, and freeze the chosen weights
before the final comparison. Default multipliers are one; they are a starting
point, not a claim of optimal tuning.

### 2. Run substantial learning experiments

The supplied RL-LQR and RL-CLF models are 100-interaction smoke checks.
Train with `course_comparison.json`, inspect learning/success trends, then
increase budgets and repeat independent seeds. Time and fuel objectives
require separate experiments. Match final-test cases across methods and
report unsuccessful transfers.

### 3. Develop the scientific analysis

MATLAB now saves actions, weights, K/P, acceleration/thrust, and frozen-P
diagnostics for every case. Use these histories to examine controller
behavior and infeasibility. Aggregate variability across training seeds,
create learning curves, and justify the comparison and stability assumptions.
Do not interpret sampled residuals across changing P as a formal proof.

### 4. Optional paper extensions

- PSO for a stronger automated fixed-parameter benchmark.
- Additional greedy CLF variants and Algorithm 1 nongreedy control.
- The paper's RTN RL-only baseline.
- Nonlinear Keplerian validation and out-of-plane robustness cases.
- Independent optimal-control solutions before quoting gaps to optimum.

These remain unimplemented. Report only the implemented subset unless the
corresponding extensions and experiments are completed.

### Suggested work packages

| Work package | Handoff |
| --- | --- |
| Manual control design | Documented weights, validation cases, fixed-controller analysis |
| PPO experiments | Configs, completed models, budgets/seeds, validation records |
| MATLAB evaluation | Common cases, traceable comparison tables and histories |
| Analysis / writing | Supported claims, assumptions, figures, and limitations |

Share the policy MAT export for MATLAB-only evaluation, or the complete
model/settings run for Python work. Exclude `.venv` and caches from source
sharing. Read `matlab/README.md` for commands and the short function map.

## Paper settings and our implementation choices

| Topic | Relationship to the paper |
| --- | --- |
| Physics / mission constants | Based on CWH and Table I, converted to SI |
| Success / rewards | Based on the ellipsoid and equations (31)-(32) |
| Networks | Four 64-unit ReLU hidden layers here; paper explores 4, 6, 8 |
| PPO batch / epochs / discount | Reported values: 50 / 10 / 1 |
| Initial action standard deviation | Reported 0.1 |
| PPO clipping | Table II says 0.1; prose says 0.2. We choose 0.2 and linear decay |
| Rollout length / GAE lambda | Our choices: 200 / 0.95 |
| Action scaling | Our positive log bounds and dimensional base weights |
| Observation scaling | Our fixed position / velocity / mass scales |
| RL-LQR normalization | Smoothed near zero control; a departure |
| Fixed baselines | Configurable manual weights, without PSO search |
| CLF coverage | LQR-reference default, original minimum-effort option; no nongreedy control |
| RL-only | Direct CWH-vector interface; RTN still needed |
| Observation memory | `paper7` default; experimental `markov9` extension |
| Validation | Linear model in Python/MATLAB; numerical and policy-parity checks |

Direction regularization uses a band of 1% of maximum acceleration. Exact
normalization near `Kx=0` caused RK45 switching/chatter in an earlier trial.
Smoothing reduces thrust near that point and must be disclosed with results.
A per-decision integration evaluation budget makes pathological switching
raise an error instead of running indefinitely.

Keep stability and optimality separate. LQR optimizes an unconstrained
quadratic cost under the usual assumptions. Mission objectives here are
transfer time or delta-v under bounded thrust. CLF decrease, feasibility,
and mission performance require separate assessment.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `No module named spacecraft_rl` | Editable install from the folder with `pyproject.toml`; use the project Python |
| Activation blocked | Use `.\.venv\Scripts\python.exe` directly |
| Model not found | Replace the placeholder; use a completed folder with `model.zip` / `settings.json` |
| Config edit has no effect on a saved policy | Evaluation uses saved settings; changed tasks need new training |
| Observation-size mismatch | Check `paper7` versus `markov9` |
| Rollout/batch error | Compatible values, e.g. `n_steps=200`, `batch_size=50` |
| Integration budget exceeded | Inspect switching, scales, regularization; failed integration is not a result |
| Zero success / null successful-case means | No case docked; inspect terminal errors and trajectories |
| Positive CLF residual | Check available thrust, decay, and frozen-P assumption |
| Position close but success false | Check velocity and combined ellipsoid |
| No best checkpoint | Smoke skips validation; normal runs must reach its interval |
| No action/thrust plot | MATLAB logs the histories; Python CSVs still need this logging |
| Outputs in unexpected folder | `runs` / `results` are relative to current terminal folder |

Run existing tests/environment checks after changes to physics, controller
interfaces, observations, actions, or termination. Add targeted numerical
checks for new controller/PSO mathematics; SB3's checker alone does not
validate those equations.

## Library references

This guide describes our code. These official references explain library
APIs. Match run-recorded versions for version-specific behavior; the
versioned SB3 links are introductory references.

- [SB3 PPO](https://stable-baselines3.readthedocs.io/en/v2.7.0/modules/ppo.html)
- [SB3 actor/critic networks](https://stable-baselines3.readthedocs.io/en/v2.7.0/guide/custom_policy.html)
- [SB3 custom environments](https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html)
- [Gymnasium environment API](https://gymnasium.farama.org/api/env/)
- [Gymnasium termination and time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
