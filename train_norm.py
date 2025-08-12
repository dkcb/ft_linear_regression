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

def load_data(file_path):
    try:
        data = numpy.loadtxt(file_path, delimiter=',', skiprows=1)
        X = data[:, 0].reshape(-1, 1)  # Reshape to 2D array
        y = data[:, 1]
        # Add bias term column
        X = numpy.c_[numpy.ones(X.shape[0]), X]
        # Normalize features
        X_norm, mean, std = normalize_features(X)
        return X_norm, y, mean, std
    except Exception as e:
        sys.exit(f"Error loading data from {file_path}: {e}")

def gradient_descent(X, y, alpha=0.001, iters=1000):  # Reduced learning rate
    m = len(y)
    theta = numpy.zeros(2)
    cost_history = []
    
    for _ in range(iters):
        predictions = X.dot(theta)
        errors = predictions - y
        theta -= (alpha / m) * (X.T.dot(errors))
        cost = (1/(2*m)) * numpy.sum(errors**2)
        cost_history.append(cost)
        
        # Early stopping if cost is nan
        if numpy.isnan(cost):
            print("Warning: Cost became NaN. Stopping early.")
            break
    
    print(f"Final cost: {cost_history[-1]:.6f}")
    return theta

def save_theta(theta, output_file):
    try:
        numpy.savetxt(output_file, theta, delimiter=',')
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

    X, y, mean, std = load_data(args.data_file)
    theta = gradient_descent(X, y, args.alpha, args.iters)
    
    # Save theta along with normalization parameters
    params = numpy.array([theta[0], theta[1], mean, std])
    save_theta(params, args.output_file)
    print("Training completed successfully.")
    print(f"Final theta values: {theta}")
    print(f"Model parameters saved to {args.output_file}")
    print("You can now use the 'predict.py' script to estimate prices using the trained model.")

if __name__ == "__main__":
    main()