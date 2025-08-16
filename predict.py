#!/usr/bin/env python3

import sys
import os
import math

# Maximum reasonable mileage for a car (in km)
MAX_MILEAGE = 1000000  # 1 million km

def parse_args():
    """Parse and validate command-line arguments."""
    if len(sys.argv) < 2:
        print("Usage: python predict.py mileage [theta.csv]")
        sys.exit(1)
    
    try:
        mileage = float(sys.argv[1])
        if not (0 <= mileage <= MAX_MILEAGE):
            print(f"Error: Mileage must be between 0 and {MAX_MILEAGE} km.")
            sys.exit(1)
    except ValueError:
        print("Error: Mileage must be a valid number.")
        sys.exit(1)
    
    theta_file = sys.argv[2] if len(sys.argv) > 2 else "theta.csv"
    if not os.path.exists(theta_file):
        print(f"Error: Theta file '{theta_file}' does not exist.")
        sys.exit(1)
        
    return mileage, theta_file

def load_theta(theta_file):
    """
    Load and validate theta parameters from a CSV file.
    """
    try:
        with open(theta_file, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]

        # 1. Check that the file contains exactly one non-empty line.
        if len(lines) != 1:
            print(f"Error: Theta file '{theta_file}' must contain exactly one line with two values.")
            sys.exit(1)

        # 2. Split the line and check for exactly two values.
        parts = lines[0].split(",")
        if len(parts) != 2:
            print("Error: The line in the theta file must contain exactly two comma-separated values.")
            sys.exit(1)

        # 3. Parse and validate the two theta values.
        try:
            theta0 = float(parts[0].strip())
            theta1 = float(parts[1].strip())
        except ValueError:
            print("Error: Theta values must be valid floating-point numbers.")
            sys.exit(1)

        # 4. Check for non-finite numbers.
        if math.isnan(theta0) or math.isinf(theta0) or math.isnan(theta1) or math.isinf(theta1):
            print("Error: Theta values must be finite numbers (not NaN or Inf).")
            sys.exit(1)
        return theta0, theta1

    except Exception as e:
        print(f"Error: Could not read or process theta file '{theta_file}': {e}")
        sys.exit(1)

def predict_price(mileage, theta0, theta1):
    """Predict price based on mileage and theta parameters."""
    price = theta0 + (theta1 * mileage)
    
    if math.isnan(price) or math.isinf(price):
        print("Error: Prediction resulted in an invalid value (NaN or Inf).")
        sys.exit(1)
        
    return price

def main():
    """Main function to run the prediction."""
    mileage, theta_file = parse_args()
    theta0, theta1 = load_theta(theta_file)
    predicted_price = predict_price(mileage, theta0, theta1)
    
    print(f"For a mileage of {mileage:,.0f} km, the estimated price is: {predicted_price:,.0f}")

if __name__ == "__main__":
    main()