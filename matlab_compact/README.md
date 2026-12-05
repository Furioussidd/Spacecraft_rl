# Two-file MATLAB comparison

Open **run_comparison.m** in MATLAB and press **Run**. Base MATLAB is enough.
The original modular MATLAB folder is not needed by this package.

| File | What your team uses it for |
| --- | --- |
| `run_comparison.m` | Edit model files, case count, and the two fixed baselines |
| `spacecraft_compare.m` | Simulation, controllers, policy evaluation, plots, and checks |
| `exports/*.mat` | Six final trained policies; these are data files |
| `initial_states.csv` | Thirty saved test cases shared by every controller |

The engine collects the existing helper functions into one file. There are
fewer MATLAB files to manage; the controller mathematics is retained.

Verified in MATLAB R2025b on December 3, 2026: the standalone checks passed,
all six exports matched Python, and all 240 transfers docked without
numerical errors or thrust-limit violations. Full-transfer mean results
also agree with the corresponding Python evaluations.

## What running does

1. Check dynamics, controller equations, bounds, and docking events.
2. Check all six policy exports against their Python reference calculations.
3. Run fixed LQR, fixed CLF, RL-LQR seeds 0-2, and RL-CLF seeds 0-2.
4. Give all eight controllers the same thirty initial states: 240 transfers.
5. Save success, time, delta-v, thrust, and CLF diagnostics.

Policies stay fixed during evaluation. MATLAB runs their actor networks;
it does not train them or replay a predetermined thrust history. The cases
are from the existing planar CWH task, not nonlinear or out-of-plane tests.

The fixed LQR uses the weights selected on the earlier validation cases:
`q=[0.3;0.3;0.3;1;1;1]`, `r=[0.3;0.3;0.3]`. The fixed CLF keeps its own
default weights, all ones. Changing one baseline does not change the other.
No PSO or nongreedy controller is included.

Compare fixed LQR against RL-LQR, and fixed CLF against RL-CLF. The LQR
controllers use throttle 0.5. CLF uses that throttle for its LQR reference,
but its correction can use full physical thrust. A direct CLF/LQR speed
comparison also reflects this difference in allowed thrust.

## Results

Each run creates a new folder under `results`:

| Output | Use |
| --- | --- |
| `summary.csv` | Four controller families; success and successful-case means; variation between training seeds |
| `per_seed.csv` | Each of the eight controllers separately |
| `episodes.csv` | Every attempt, including numerical failures and CLF infeasibility |
| `initial_states.csv` | Exact cases used |
| `comparison.png` | One shared case, with seed 0 as the predetermined RL example |
| `report_figures/` | Three report figures in 300 dpi PNG and vector PDF |
| `experiment.mat` | All trajectories, decisions, settings, sources, tables, and check results |

The RL family summaries contain 30 cases times 3 seeds, not 90 independent
initial states. Time/delta-v means include successful transfers only; always
report success rates alongside them. CLF infeasibility fractions count
adaptive solver samples, not elapsed time. Docking does not prove exponential
stability, especially when the requested decay is infeasible or P changes.

The figure shows trajectories, position/speed error, delta-v, thrust relative
to its physical limit, and the CLF residual divided by V. Positive residual
means the requested frozen-P decrease was violated. Full V, residual,
feasibility, and parameter histories are available inside `experiment.mat`.

The report figures use seed 0 for each RL controller in the full run:

| Report image | Contents |
| --- | --- |
| `01_trajectories_and_acceleration` | Fixed and learned trajectories on the first shared case, plus RL acceleration components, magnitude, and physical limit |
| `02_test_trajectory_overlays` | The 30 starting-state trajectories for each RL controller, with the example case highlighted |
| `03_clf_decay_residual` | Fixed and learned CLF residuals on the example case, with infeasible solver samples marked |

Use the PNG files in slides or Word and the vector PDFs in LaTeX. To export
figures from a previous run, set `settings.saved_experiment_file` in
`run_comparison.m` to the path of its `experiment.mat` and press **Run**.
This saves figures directly in the new output folder using the saved data.
The compact ZIP includes the finished 30-case figures in `report_figures/`.

For a quick check, set `settings.number_cases = 1`. The default is 30.
Leave `settings.run_checks = true` for the first run on another computer.
Do not select new baseline weights using these test cases; tune on separate
validation cases and freeze the choice before making the final comparison.
