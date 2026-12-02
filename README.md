# STR-SNN-EEG

Research code for EEG Spiking Transformer experiments with STR-style token
pruning and EEG-aware token scoring.

## Code layout

- `eeg_seed/`: SEED dataset training, pruning experiments, evaluation, and
  efficiency analysis.
- `egg_deap/`: DEAP dataset training, pruning experiments, evaluation, and
  efficiency analysis.

## Data and outputs

Datasets, checkpoints, logs, and generated results are not included. Obtain the
SEED and DEAP datasets separately and place them under `eeg_seed/data/seed/` and
`egg_deap/data/deap/`, respectively, or pass another location with `--data_dir`.
Follow the datasets' original access and usage terms.

Run scripts from their project directory. Training outputs are written to local
`results/` or `checkpoints/` directories, which are excluded from version
control.

## Environment

Install PyTorch for the target hardware, plus NumPy, SciPy, scikit-learn,
SpikingJelly, and timm. Plotting and analysis scripts may also require pandas
and Matplotlib. The DEAP model uses SpikingJelly's CuPy backend, so a compatible
CuPy installation may be needed for GPU runs.

The original experiments used different environments; dependency versions are
not pinned in this repository.
