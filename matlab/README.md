# MATLAB spacecraft comparison

For the two-file version with all six trained policies, use
`../matlab_compact/run_comparison.m`. See `../matlab_compact/README.md`.
This folder retains the modular implementation.

Train policies in Python. Run fixed and learned controllers in the same
MATLAB simulator. Base MATLAB is enough: the code uses `lqr`/`lyap` if
installed and includes equation-solver fallbacks otherwise. No Simulink,
Python connection, ONNX converter, or Deep Learning Toolbox is needed here.

## Run it

For the standalone ZIP, extract it, make the extracted folder MATLAB's
current folder, and run `run_demo`. The Python commands below require the
full `spacecraft_rl` project, not just the standalone MATLAB package.

In MATLAB:

```matlab
addpath('C:/UW/aa_583/spacecraft_rl/matlab')
run_demo
```

Change the path on another computer. The demo compares fixed LQR, fixed CLF,
and the included RL-LQR/RL-CLF smoke policies on one nominal case. Included
policies have only **100 training interactions each**: they test the pipeline,
not learning performance. Their labels include `[SMOKE]`.

The command prints a summary and saves `comparison.png`, CSVs, and MAT files
under `matlab/results/<timestamp>`. If no exported policies exist, it runs
the two fixed controllers. If `exports/policy.mat` exists, the default demo
uses that policy instead of the smoke models. Supply files explicitly for
a particular comparison:

```matlab
compare_controllers({'exports/course_smoke_lqr.mat', ...
                     'exports/course_smoke_clf_lqr_reference.mat'}, 5)
```

Every controller gets the same cases. Case 1 is nominal; other initial
positions use fixed random samples. `initial_states.csv` saves them.

## What to read or change

| File | Purpose |
| --- | --- |
| `spacecraft_config.m` | Physical settings and manual Q/R multipliers |
| `simulate_transfer.m` | Main simulation loop; read this first |
| `cwh_matrices.m`, `spacecraft_dynamics.m` | Equations of motion and mass loss |
| `make_controller.m` | Decode parameters and compute K/P once per decision |
| `lqr_clf_matrices.m` | Riccati and Lyapunov equation solves |
| `control_acceleration.m` | Feedback acceleration and thrust bounds |
| `policy_observation.m`, `policy_forward.m` | Observation scaling and actor calculation |
| `compare_controllers.m`, `plot_comparison.m` | Matched cases, outputs, and nominal-case figure |
| `check_matlab.m`, `check_python_parity.m` | Numerical validation |

Manual shaping is in `spacecraft_config.m`:

```matlab
c.baseline_q_multipliers = [1; 1; 1; 1; 1; 1]; % position, then velocity
c.baseline_r_multipliers = [1; 1; 1];             % acceleration effort
```

The physical matrices are `Q=diag(q./state_scale.^2)` and
`R=diag(r/(thrust/initial_mass)^2)`. Increase or decrease relative penalties,
document the candidates, and select on validation cases. Multiplying Q and
R together by the same factor does not change K. No PSO is used.

With imported policies, their export supplies the shared physical task.
Manual Q/R still come from `spacecraft_config.m`. Fixed throttle/decay come
from training settings so the nine-output comparison isolates Q/R adaptation.
The LQR pair uses the same smoothed direction/throttle law, rather than
comparing clipped `-Kx` against a differently normalized RL control.
New CLF runs use `c.clf_form = 'lqr_reference'`. The fixed CLF uses this
manual setting even when an older LQR export supplies the shared physics.
Old CLF exports without this setting retain their original `minimum_effort`
behavior, and comparison labels identify each CLF formulation.

## Training and export

You can open `src/spacecraft_rl/train.py` in VS Code, choose the project's
`.venv` interpreter, and click **Run Python File**. Its defaults already use
the course configuration below. Change `DEFAULT_MODE` / `DEFAULT_STEPS`
near the top of that file to choose the controller and budget.

In PowerShell, from `spacecraft_rl`, train using the new course configuration:

```powershell
.\.venv\Scripts\python.exe -m spacecraft_rl.train --mode rl_lqr --config configs\course_comparison.json --steps 4000 --seed 0
```

Replace `rl_lqr` with `rl_clf` for a separate CLF run. This configuration has
**nine Q/R outputs**, fixed throttle 0.5, and fixed CLF decay `1e-4 /s`.
4000 interactions is an initial experiment, not a full reproduction budget.
Start fresh when training the updated CLF; old models were trained with a
different controller. The new CLF smoke export has 100 interactions and is
only a pipeline check. Older exports are retained unchanged.

Copy the exact printed run directory into the export command:

```powershell
.\.venv\Scripts\python.exe -m spacecraft_rl.export_matlab --run 'runs\PASTE_RUN_DIRECTORY_HERE' --output 'matlab\exports\policy.mat'
```

`--checkpoint best` exports the validation-best model instead of final
`model.zip`; it requires `best/best_model.zip` to exist. Use separate output
names when retaining both RL-LQR and RL-CLF. Do not overwrite the supplied
smoke exports unless intentionally replacing them.

The MAT file contains the actor weights/biases, settings, model provenance,
and Python reference calculations. MATLAB needs this file, not the Python
virtual environment. The exporter also supports old eleven-output policies
that learn decay/throttle; those are not Q/R-only experiments.

Before using an export in a comparison, run:

```matlab
check_matlab
check_python_parity('exports/policy.mat')
```

The latter checks observation/action scaling, Q/R, K/P, acceleration, state
derivatives, and a two-decision closed-loop trajectory against Python.

## What the simulation does

1. Build observation from current position, velocity, and mass.
2. For RL, evaluate the frozen actor; for fixed control, use manual weights.
3. Compute Q/R, K, and P once for this 0.25-revolution decision interval.
4. Run `ode45`. Feedback acceleration uses its current state and stays within
   `thrust/mass`. Integrate mass loss and delta-v too.
5. Detect docking or the mass floor inside the interval; otherwise repeat
   until the 10-revolution deadline.

State order: `[x y z vx vy vz mass delta_v]`. Units: m, s, kg, N.
Docking requires `||position||^2/1^2 + ||velocity||^2/0.001^2 <= 1`.

P comes from `(A-B*K)'*P + P*(A-B*K) = -Q`. The default CLF minimizes
`||u-u_reference||^2` subject to `2*x'*P*(A*x+B*u)+lambda*V <= 0` and
`||u|| <= thrust/mass`. The reference uses the smoothed LQR direction and
configured throttle. Corrections can use the full physical thrust limit.

The control calculation projects onto both constraints together. With
`g=2*B'*P*x` and `b=2*x'*P*A*x+lambda*V`, the request is feasible exactly
when `b-(thrust/mass)*norm(g) <= 0`. Otherwise the fallback uses the direction
giving the greatest available decrease; it does not satisfy the requested
decay. If `g=0`, control cannot affect the derivative and the reference is
retained. Set `c.clf_form='minimum_effort'` for the original coasting law.

P is frozen within each interval, so sampled residuals are not a stability
proof across changes in P. No PSO or automatic Q/R tuning is implemented.

## Outputs

- `summary.csv`: success rate over all attempts; time/delta-v means over
  successful cases only. NaN means no successful case for that mean.
- `episodes.csv`: every case's success, termination reason, terminal errors,
  reward, time, delta-v, CLF formulation, and sampled infeasibility/violation.
- `comparison.png`: nominal-case trajectory, distance, speed, and delta-v.
- `method_XX_case_XXX.csv`: state, acceleration, thrust, frozen-P V/residual,
  minimum possible residual, feasibility, condition satisfaction, fallback,
  and decision interval. Duplicate times mark interval boundaries.
- `method_XX_case_XXX.mat`: same histories plus decisions with observations,
  actions, decoded weights, K, and P.
- `experiment.mat`: configurations, input policy metadata, and exact cases.

Delta-v is in m/s; multiply by 1000 for mm/s paper tables. Fixed/default
weights and smoke policies may miss the target. Report those failures; do
not describe the supplied demonstration as evidence of learning improvement.
Infeasibility/violation fractions count adaptive solver samples, not elapsed
time. Successful docking alone does not imply the CLF condition always held.
