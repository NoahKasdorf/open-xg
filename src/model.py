import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.dataset import ROOT, load_dataset, save_predictions

MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

feature_sets = [
    "geometry", "base", "base_ff", "base_ff_no_tags",
    "geometry_360", "base_360", "base_ff_360",
]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


for feature_set in feature_sets:
    print(f"\nRunning Logistic Regression: {feature_set}")

    X_train, y_train, _ = load_dataset("train", feature_set=feature_set)
    X_valid, y_valid, meta_valid = load_dataset("valid", feature_set=feature_set)
    X_test, _, meta_test = load_dataset("test", feature_set=feature_set)

    model = Pipeline([
        # add_indicator adds a column saying which values were filled in
        # (the 360 columns are blank for 95% of shots)
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            penalty="l2",
            C=1.0,
            max_iter=1000,
            random_state=42
        ))
    ])

    # Train the model on train only
    model.fit(X_train, y_train)

    valid_raw = model.predict_proba(X_valid)[:, 1]
    test_raw = model.predict_proba(X_test)[:, 1]
    print(f"Valid log-loss (uncalibrated): {log_loss(y_valid, valid_raw):.4f}")

    # Fit the calibrators on valid only. Platt works on the log-odds, not on p
    platt = LogisticRegression(penalty=None, max_iter=1000)
    platt.fit(logit(valid_raw).reshape(-1, 1), y_valid)

    isotonic = IsotonicRegression(out_of_bounds="clip")
    isotonic.fit(valid_raw, y_valid)

    # Save valid and test predictions. The calibrators were fit on valid, so only
    # the raw valid predictions are a fair score there
    for split, raw, meta in [("valid", valid_raw, meta_valid), ("test", test_raw, meta_test)]:
        predictions = {
            "raw": raw,
            "platt": platt.predict_proba(logit(raw).reshape(-1, 1))[:, 1],
            "isotonic": isotonic.predict(raw),
        }
        for method, p in predictions.items():
            save_predictions(
                meta["shot_id"],
                np.clip(p, 1e-6, 1 - 1e-6),
                f"lr_{feature_set}_{method}_{split}"
            )

    # Save the model together with its calibrators
    joblib.dump(
        {"model": model, "platt": platt, "isotonic": isotonic},
        MODELS / f"lr_{feature_set}.joblib"
    )

    print(f"Completed: {feature_set}")

print("\nAll Logistic Regression runs completed!")
