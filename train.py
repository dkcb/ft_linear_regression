def main():
    import argparse
    import os
    import sys

    # Add the parent directory to the system path
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from src.train import train  # Import the train function from src.train

    parser = argparse.ArgumentParser(description="Train a linear regression with specified parameters.")
    
    # Add arguments for training parameters
    parser.add_argument("--data_file", required=true, default="data.csv", help="training set.")
    parser.add_argument("--alpha", type=float, default=0.01, help="learning rate")
    parser.add_argument("--iters", type=int, default=1000, help="Number of iterations for training")
    parser.add_argument("--output_file", default="theta.csv", help="File to save the theta values")
    args = parser.parse_args()

    # Call the train function with parsed arguments
    train(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate)