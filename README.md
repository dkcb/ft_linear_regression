# ft_linear_regression

A 42 / Codam machine-learning project: predict a car's **price** from its **mileage** using a linear regression model trained from scratch with **gradient descent** — no ML libraries for the math.

```
price = theta0 + theta1 * mileage
```

## How it works

1. **`train.py`** loads `data.csv` (km, price), min-max **normalizes** both columns for numerical stability, then runs **batch gradient descent** to learn `theta0` and `theta1`. The parameters are denormalized back to the real price/km scale and written to `theta.csv`. Includes guards against divergence and `NaN`.
2. **`predict.py`** loads `theta.csv` and estimates the price for a given mileage, validating all inputs.
3. **`visual.py`** plots the data points against the learned regression line (matplotlib).

## Usage

```bash
# Train (alpha and iterations are optional; defaults: 1e-2, 10000)
python3 train.py data.csv 0.1 5000 theta.csv

# Append "perr" to also print the final training error in euros
python3 train.py data.csv 0.1 5000 theta.csv perr

# Predict the price for a given mileage
python3 predict.py 50000 theta.csv

# Visualize data + regression line
python3 visual.py
```

## Files

| File | Purpose |
|---|---|
| `train.py` | Trains the model via gradient descent, writes `theta.csv` |
| `predict.py` | Predicts price for a given mileage |
| `visual.py` | Plots data and the fitted line |
| `data.csv` | Training data (`km,price`) |
| `theta.csv` | Learned parameters (`theta0,theta1`) |

## Requirements

- Python 3
- `matplotlib` (for `visual.py` only): `pip install matplotlib`

## What I learned

- Implementing gradient descent and the MSE cost function by hand
- Why feature **normalization** matters for convergence, and how to denormalize parameters afterward
- Practical numerical safeguards (divergence detection, `NaN`/`Inf` checks) and defensive input validation
