from data_loader import load_data
from preprocessing import preprocess_data
from analysis import generate_visualizations
from model import train_model

def main():

    print("Loading dataset...")

    data = load_data("../data/customer_churn.csv")

    print("\nDataset Preview:\n")
    print(data.head())

    print("\nGenerating visualizations...")

    generate_visualizations(data)

    print("Visualization saved.")

    print("\nPreprocessing data...")

    X_train, X_test, y_train, y_test = preprocess_data(data)

    print("Training model...")

    accuracy, report = train_model(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\nModel Accuracy:")
    print(accuracy)

    print("\nClassification Report:\n")
    print(report)

    # Save report
    with open("../outputs/report.txt", "w") as file:
        file.write(f"Accuracy: {accuracy}\n\n")
        file.write(report)

    print("\nProject completed successfully.")
    print("Files saved inside outputs folder.")

if __name__ == "__main__":
    main()