"""Train a simple linear regression model (price as a function of mileage).

The model is fit with batch gradient descent on min-max normalized features,
then the learned parameters are denormalized back to the original scale and
saved to a CSV so that predict.py can use them directly.

Usage:
    python train.py data.csv [alpha] [iterations] [theta.csv] [perr]
"""

import sys
import csv
import math

# ------------------ argument parsing ------------------

def parse_args():
    """Parse CLI arguments.

    Returns (data_file, alpha, iterations, out_file, perr), where perr is 1 when
    the optional final "perr" flag is present (prints the final training error).
    """
    if len(sys.argv) < 2:
        print("Usage: python train.py data.csv alpha iterations [theta.csv]")
        sys.exit(1)

    data_file = sys.argv[1]

    # learning rate (default 1e-2)
    try:
        alpha_arg = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-2
        if alpha_arg <= 0:
            print("Error: Alpha must be a positive number.")
            sys.exit(1)
    except ValueError:
        print("Error: Alpha must be a valid number.")
        sys.exit(1)

    # iterations (default 10000)
    try:
        iters = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
        if iters <= 0:
            print("Error: Number of iterations must be positive.")
            sys.exit(1)
    except ValueError:
        print("Error: Number of iterations must be a valid integer.")
        sys.exit(1)

    out_file = sys.argv[4] if len(sys.argv) > 4 else "theta.csv"
    perr = 1 if (len(sys.argv) > 5 and sys.argv[5] == "perr") else 0
    return data_file, alpha_arg, iters, out_file, perr

# ------------------ helpers ------------------

def load_data(path):
    """Read (mileage, price) pairs from a CSV, skipping the header and bad rows."""
    X, y = [], []
    with open(path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            try:
                xi, yi = float(row[0]), float(row[1])
            except ValueError:
                continue
            X.append(xi)
            y.append(yi)
    if len(X) == 0:
        raise ValueError("Dataset is empty or invalid")
    return X, y

def normalize(arr):
    """Min-max scale a list to [0, 1]; also return the min/max for denormalizing."""
    a_min, a_max = min(arr), max(arr)
    if abs(a_max - a_min) < 1e-12:
        raise ValueError("Feature has zero variance, cannot normalize")
    normed = [(a - a_min) / (a_max - a_min) for a in arr]
    return normed, a_min, a_max

# ------------------ training ------------------

def train(X, y, alpha, iters):
    """Fit theta0/theta1 with batch gradient descent on normalized data.

    Training happens in normalized space for numerical stability, then the
    parameters are converted back to the real price/km scale before returning.
    """
    X_norm, X_min, X_max = normalize(X)
    y_norm, Y_min, Y_max = normalize(y)

    theta0, theta1 = 0.0, 0.0
    m = len(X)

    last_cost = float("inf")

    for it in range(1, iters + 1):
        preds = [theta0 + theta1 * xi for xi in X_norm]
        errors = [pi - yi for pi, yi in zip(preds, y_norm)]

        d0 = sum(errors) / m
        d1 = sum(e * xi for e, xi in zip(errors, X_norm)) / m

        # update
        theta0 -= alpha * d0
        theta1 -= alpha * d1

        # protections
        if math.isnan(theta0) or math.isnan(theta1):
            raise ValueError("NaN detected in parameters, reduce alpha")

        cost = sum(e**2 for e in errors) / (2*m)

        if cost > last_cost * 10:
            raise ValueError("Divergence detected: cost exploded, reduce alpha")

        last_cost = cost

    # ---- denormalize learned parameters back to the original price/km scale ----
    scale_x = (X_max - X_min)
    scale_y = (Y_max - Y_min)

    theta1_real = theta1 * scale_y / scale_x
    theta0_real = Y_min + (theta0 * scale_y) - theta1_real * X_min
    err_real = theta1_real + theta0_real

    return err_real, theta0_real, theta1_real

# ------------------ main ------------------

if __name__ == "__main__":
    try:
        datafile, alpha, iters, thetafile, perr = parse_args()
        X, y = load_data(datafile)

        print(f"Starting training: n={len(X)}, alpha={alpha}, iters={iters}")

        err, t0, t1 = train(X, y, alpha, iters)
        if perr == 1:
            print(f"Final ERROR (in euros): {err ** 0.5:.0f} €")

        with open(thetafile, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([t0, t1])

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
