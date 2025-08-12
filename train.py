import argparse
import os
import sys
import numpy

def normalize_features(X):
    # Skip the bias column (first column)
    X_norm = X.copy()
    mean = numpy.mean(X[:, 1])
    std = numpy.std(X[:, 1])
    X_norm[:, 1] = (X[:, 1] - mean) / std
    return X_norm, mean, std

def load_data():
    """Load mileage and price data from CSV file"""
    try:
        # Skip first row (headers) and load two columns
        data = numpy.loadtxt("data.csv", delimiter=',', skiprows=1)
        mileage = data[:, 0]  # First column: mileage
        price = data[:, 1]    # Second column: price
        return mileage, price
    except Exception as e:
        print(f"Error reading data.csv: {e}")
        exit()

def train_model(mileage, price, learning_rate=0.0000001, iterations=1000):
    """Train the model to find best theta values"""
    # Initialize variables
    number_of_cars = len(mileage)
    theta0 = 0  # Starting point for price when mileage = 0
    theta1 = 0  # Starting point for price change per km
    
    # Training loop
    for _ in range(iterations):
        # Calculate predicted prices with current theta values
        predicted_prices = theta0 + theta1 * mileage
        
        # Calculate errors
        errors = predicted_prices - price
        
        # Update theta values
        theta0 = theta0 - learning_rate * (1/number_of_cars) * sum(errors)
        theta1 = theta1 - learning_rate * (1/number_of_cars) * sum(errors * mileage)
        
    return theta0, theta1

def save_results(theta0, theta1):
    """Save theta values to file"""
    try:
        numpy.savetxt("theta.csv", [theta0, theta1], delimiter=',')
        print(f"Model saved! Values:\ntheta0 (base price): {theta0:.2f}\ntheta1 (price change per km): {theta1:.2f}")
    except Exception as e:
        print(f"Error saving results: {e}")
        exit()

def main():
    # Add the parent directory to the system path
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    parser = argparse.ArgumentParser(description="Train a linear regression with specified parameters.")
    
    # Add arguments for training parameters
    parser.add_argument("--data_file",  default="data.csv", help="training set.") # required=True
    parser.add_argument("--alpha", type=float, default=0.01, help="learning rate")
    parser.add_argument("--iters", type=int, default=1000, help="Number of iterations for training")
    parser.add_argument("--output_file", default="theta.csv", help="File to save the theta values")
    args = parser.parse_args()

    print(f"Training with data file: {args.data_file}, learning rate: {args.alpha}, iterations: {args.iters}, output file: {args.output_file}")
    # Call the train function with parsed arguments

    mileage, price = load_data()
    theta0, theta1 = train_model(mileage, price, args.alpha, args.iters)
    
    # Save theta along with normalization parameters
    params = numpy.array([theta0, theta1])
    save_results(params, args.output_file)
    print("Training completed successfully.")
    print(f"Final theta values: {params}")
    print(f"Model parameters saved to {args.output_file}")
    print("You can now use the 'predict.py' script to estimate prices using the trained model.")

if __name__ == "__main__":
    main()