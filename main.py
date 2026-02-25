from data import make_dataset
from model import train_model
from evaluation import evaluate_model


def main():
    df = make_dataset(n=10000, seed=42)

    model, X_test, y_test, y_pred = train_model(df, test_size=0.2, random_state=42)

    evaluate_model(y_test, y_pred)
    
    import pandas as pd

    feature_names = X_test.columns
    coefficients = pd.Series(model.coef_, index=feature_names)

    print("\nFeature Coefficients:")
    print(coefficients.sort_values(ascending=False))


if __name__ == "__main__":
    main()