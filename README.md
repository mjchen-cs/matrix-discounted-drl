# Matrix-discounted distributional RL

Code and results for the paper *No Universal Metric for Matrix-Discounted Distributional RL: When a Change of Coordinates Suffices and When It Cannot*.

The update is `R + Gamma Z'` with a matrix discount `Gamma`. The code compares three losses for particle critics: the adapted metric (a weighted sum of energy distances over the powers of `Gamma`), the energy distance, and max-slicing.

## Layout

- `particles/`: tabular problems, linear TD, the 10-state chain and the symbolic 7x7 maze. NumPy and JAX, CPU only.
- `benchmarks/`: five MO-Gymnasium tasks with multi-horizon and Taylor discounts. JAX, CPU only.
- `pixel/`: the 7x7 maze from 84x84 images, for policy evaluation and control. PyTorch, one GPU.

Every script reads and writes result files in its own folder. The `.jsonl` and `.json` files are the runs reported in the paper, one run per line in the `.jsonl` files.

## Setup

```
pip install -r requirements.txt
```

Install the PyTorch build that matches your GPU from pytorch.org. The pixel runs used PyTorch 2.11.0 with CUDA 12.8. JAX is needed only for `scale.py`, `pairwise.py`, `diverge.py`, `diverge_length.py`, `neural_problem.py`, `neural_checks.py` and `benchmarks/`. MO-Gymnasium, Box2D and MuJoCo are needed only for `benchmarks/collect.py`.

## Reproducing the paper

All figures of the main text are drawn from the stored results by `python figures.py OUTDIR` in this folder. The tables below list the runs behind them.

Run the commands inside the folder named in the heading. **Scripts marked with * overwrite the stored results**, so copy the folder first if you want to keep them. `scale.py`, `pixel_maze.py` and `pixel_control.py` skip finished runs and can be stopped and restarted. Delete their `.jsonl` files to start from zero.

### `particles/`

| Result | Command |
|---|---|
| Rates and the projected operator (Figure 3a, appendix) | `python rate_and_projection.py` * |
| Rates along one trajectory | `python markov_rate.py` * |
| Random linear problems and sampled linear TD | `python linear_td.py` * |
| Rate of linear TD | `python linear_rate.py` * |
| Linear TD along one trajectory | `python linear_markov.py` * |
| Characterization of contracting metrics | `python converse.py` * |
| Neural critic on the constructed problem (about 10 minutes, needs JAX) | `python neural_problem.py` * |
| Its two variations | `python neural_checks.py reward` *, `python neural_checks.py learned` * |
| One-step contraction ratios | `python check_contraction.py` * |
| Threshold experiment (Figure 3c, 3d) | `python threshold.py` * |
| One problem for all coordinates (Figure 3b) | `python one_problem.py` * |
| Checks for the theorem on coordinates | `python energy_coords.py`, `python direction_check.py` |
| Small tabular problems | `python table.py energy`, `python table.py maxslice`, `python table.py adapted diagonal` *, then `python table_summary.py` |
| Same table, non-normal rows of the adapted metric | `python kappa_final.py tune`, `python kappa_final.py chain`, `python kappa_final.py maze 0.03,0.01` * |
| Ablation of kappa and of sampled powers | `python kappa_td.py`, `python kappa_ablate.py` * |
| Early configuration quoted in the ablation | `python final.py` *, then `python summarize.py` |
| 10-state chain and symbolic maze | `python scale.py chain`, `python scale.py maze` |
| Error against training length (Figure 4a) | `python diverge.py`, `python diverge_length.py` (both append) |
| Ablation of kappa on evaluation seeds (Figure 5b) | `python kappa_sweep.py` (appends) |
| Minimizer of the bound over kappa for the 5-state chain | `python kappa_bound.py` |
| Optimal rate: exact leading terms and simulation (about 15 minutes) | `python optimal_rate.py simulate` * |
| Learning-rate tables | `python paper_tables.py OUTDIR` |
| Appendix figures: region where coordinates exist, rates along one trajectory, neural critic on the constructed problem | `python appendix_figures.py OUTDIR` |
| Appendix tables: linear problems, paired differences, constants in three coordinate systems | `python appendix_tables.py OUTDIR` |
| Unbiasedness and cost of the sampled gradient | `python pairwise.py` |

`final.py` reads `tune.jsonl`, the tuning runs of the early configuration, written by `particle_td.py`.

### `benchmarks/`

| Result | Command |
|---|---|
| Transitions and Monte Carlo returns (writes `data/`, about 70 MB, not included) | `python collect.py` |
| All runs, tuning and evaluation (resumes, about 1.5 hours on 4 cores) | `python bench.py` |
| Appendix table | `python bench_table.py OUTDIR` (needs `data/`) |
| Linear critics, exact projected operators (resumes, about 20 minutes on 4 cores) | `python linear_bench.py` (needs `data/`) |
| Appendix table for linear critics | `python linear_table.py OUTDIR` |

### `pixel/`

| Result | Command |
|---|---|
| Speed test and time estimate | `python pixel_maze.py --check` |
| Policy evaluation, all runs | `python pixel_maze.py` |
| Pixel columns of Table 2, learning-rate table | `python paper_pixel.py OUTDIR` |
| Control with the shear discount | `python pixel_control.py --gamma shear` |
| Appendix figures: observations, control curves | `python appendix_figures.py OUTDIR` |
| Appendix tables: single seeds, control learning rates | `python appendix_tables.py OUTDIR` |
| Summary of stored runs | `python pixel_maze.py --summary`, `python pixel_control.py --summary` |
| Gradient tests | `python test_grads.py` |

On Windows, `start.bat` checks the environment, offers to create a private one, and runs the policy-evaluation experiment.

## Method names in the result files

- In `particles/`, `scale_*.jsonl` and `diverge.jsonl` use the suffix `-raw` for training in the original coordinates. Without the suffix, training is in balanced coordinates.
- In `pixel/`, the field `coords` is `original`, `balanced` or, for control, `adjusted`.
- Seeds 100 and 101 are used only to choose learning rates. Seeds 0 and up are used for evaluation, and seeds 200 to 202 for the error against training length.
