def maim():
    parser = argparse.ArgumentParser(description="Train a model with specified parameters.")
    parser.add_argument("--theta_file", default='theta.csv', help="Path to the model dataset file.")
    args = parser.parse_args()

    theta = load_theta(args.theta_file)
    try:
        mileage = float(input("Enter the mileage: "))
    except ValueError:
        sys.exit("Invalid input for mileage. Please enter a numeric value.")

    price = estimate_price(theta, mileage)

    print(f"Estimated price for the car with mileage {mileage} is: ${price:.2f}")