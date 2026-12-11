"""Train, compare and save the SpamShield models.

Run from the project's top folder:

    python -m src.train

Needs the UCI file at data/raw/SMSSpamCollection (see README for the link).
Saves:
    models/spamshield_model.joblib  - the best model (for the app)
    models/results.csv              - test-set scores for all three models
"""

import argparse

from src.model import (DEFAULT_DATA, DEFAULT_MODEL, evaluate, load_sms, pick_best,
                       save_model, split, tune_and_train)


def main():
    parser = argparse.ArgumentParser(description="Train and compare SpamShield models")
    parser.add_argument("--data", default=DEFAULT_DATA, help="path to the SMSSpamCollection file")
    parser.add_argument("--out", default=DEFAULT_MODEL, help="where to save the best model")
    args = parser.parse_args()

    df = load_sms(args.data)
    print(f"Loaded {len(df)} messages ({df['label'].mean():.1%} spam)\n")

    X_train, X_test, y_train, y_test = split(df)
    print(f"Train: {len(X_train)}  Test: {len(X_test)}\n")

    print("Tuning with 5-fold cross-validation on the training set...")
    trained = tune_and_train(X_train, y_train)

    table = evaluate(trained, X_test, y_test)
    print("\nTest-set results (spam = positive class):")
    print(table.round(3).to_string())

    best = pick_best(table)
    path = save_model(trained[best]["model"], args.out, name=best)
    table.round(4).to_csv(path.parent / "results.csv")
    print(f"\nBest model: {best} (F1 = {table.loc[best, 'f1']:.3f})")
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
