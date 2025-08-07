import argparse
import os
import sys
import numpy as np

def load_data(file_path):
    try:
        data = np.loadtxt(file_path, delimiter=',', skiprows=1)
        X = data[:, 0]  # All columns except the last
        y = data[:, 1]  # Last column
        return X, y
    except Exception as e:
        sys.exit(f"Error loading data from {file_path}: {e}")
    
def gradient_descent(X, y, alpha, iters):
    m = len(y)
    theta = np.zeros(X.shape[1])
    for _ in range(iters):
        predictions = X.dot(theta)
        errors = predictions - y
        theta -= (alpha / m) * (X.T.dot(errors))
    return theta

def save_theta(theta, output_file):
    try:
        np.savetxt(output_file, theta, delimiter=',')
        print(f"Theta values saved to {output_file}")
    except Exception as e:
        sys.exit(f"Error saving theta to {output_file}: {e}")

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

    X, y = load_data(args.data_file)
    theta = gradient_descent(X, y, args.alpha, args.iters)
    save_theta(theta, args.output_file)
    print("Training completed successfully.")
    print(f"Final theta values: {theta}")
    print(f"Model parameters saved to {args.output_file}")
    print("You can now use the 'predict.py' script to estimate prices using the trained model.")

if __name__ == "__main__":
    main()