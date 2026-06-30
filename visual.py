#!/usr/bin/env python3
"""Plot the training data against the regression line learned by train.py.

Reads the raw (km, price) points from data.csv and the fitted parameters from
theta.csv, then draws a scatter plot of the data with the predicted line on top.
"""
import sys
import matplotlib.pyplot as plt

# ------------------ inputs ------------------

data_file = "data.csv"     # CSV with columns: km,price
theta_file = "theta.csv"   # CSV with columns: theta0,theta1

# ------------------ load data ------------------
X, y = [], []
try:
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ',' not in line:
                continue
            parts = line.split(",")
            try:
                x_val = float(parts[0])
                y_val = float(parts[1])
            except (ValueError, IndexError):
                # Skip the header row and any malformed lines.
                continue
            X.append(x_val)
            y.append(y_val)
except Exception as e:
    print("Error reading data.csv:", e)
    sys.exit(1)

if not X or not y:
    print("No valid data found in CSV.")
    sys.exit(1)

# ------------------ load theta ------------------
theta0 = theta1 = None
try:
    with open(theta_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue
            try:
                theta0 = float(parts[0])
                theta1 = float(parts[1])
            except (ValueError, IndexError):
                continue
            break  # only read the first valid line
except Exception as e:
    print("Error reading theta.csv:", e)
    sys.exit(1)

if theta0 is None or theta1 is None:
    print("Theta values not found in theta.csv")
    sys.exit(1)

# ------------------ compute predictions ------------------
y_pred = [theta0 + theta1 * xi for xi in X]

# ------------------ plot ------------------
plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='blue', label='Actual Data', s=50)
plt.plot(X, y_pred, color='red', label='Predicted Line', linewidth=2)
plt.xlabel("Mileage (km)")
plt.ylabel("Price")
plt.title("Linear Regression Prediction")
plt.legend()
plt.grid(True)
plt.show()
