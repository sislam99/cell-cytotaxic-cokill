# Repairable damage makes cytotoxic killing cooperative

A stochastic model of tumor-cell damage under repeated, repairable cytotoxic attacks, its exact theory, and a two-dimensional agent-based model.

![Figure 1](docs/fig1.png)

## Install
```
pip install -r requirements.txt
```
A C compiler (`gcc`) is also needed for the agent model.

## Reproduce
```
python reproduce.py test      # unit tests
python reproduce.py abm       # agent-model simulations
python reproduce.py data      # analytic and numerical results
python reproduce.py figures   # figures and tables
```
Or run everything at once with `python reproduce.py all`. Results are written to `results/` and figures to `output/figs/`. All random computations use fixed seeds.

## Layout
| folder | content |
|---|---|
| `cokill/` | the model library (damage process, kill rates, thresholds, stochastic escape) |
| `scripts/` | scripts that compute the results and draw the figures |
| `abm/`, `abm_experiments/` | the agent-based model (C) and its experiments |
| `tests/` | unit tests |


## Citation
DOI: to be added.


## License
MIT (see `LICENSE`).
