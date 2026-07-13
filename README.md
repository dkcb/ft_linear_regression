# ft_linear_regression

Predicts a car's price from mileage with gradient-descent linear regression — the math hand-written, no ML libraries.

## Files

- `train.py` — trains the model on `data.csv` and saves `theta`.
- `predict.py` — interactive price predictor.
- `estimate.py` / `mse.py` — error estimation helpers.
- `plot.py` — plots the data and regression line.
- `data.csv` — sample dataset.

## Usage

```bash
python train.py
python predict.py
python plot.py
```

## Notes

Includes normalization plus divergence/NaN safeguards.
