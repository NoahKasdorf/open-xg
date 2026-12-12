import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

from src.dataset import ROOT, load_dataset, save_predictions

MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

feature_sets = [
    "geometry", "base", "base_ff", "base_ff_no_tags",
    "geometry_360", "base_360", "base_ff_360",
]

# The first grid's best settings were all on its edge, so this goes further
# and adds regularization. The search tries 20 random combinations of these.
parameters = {
    "learning_rate": [0.02, 0.03, 0.05, 0.1],
    "max_iter": [100, 200, 400, 600],
    "max_leaf_nodes": [7, 15, 31],
    "max_depth": [None, 4, 6],
    "min_samples_leaf": [20, 50, 100, 200],
    "l2_regularization": [0.0, 0.1, 1.0, 10.0],
}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


for feature_set in feature_sets:
    print(f"\nRunning Gradient Boosting: {feature_set}")

    X_train, y_train, meta_train = load_dataset("train", feature_set=feature_set)
    X_valid, y_valid, meta_valid = load_dataset("valid", feature_set=feature_set)
    X_test, _, meta_test = load_dataset("test", feature_set=feature_set)

    # Tune hyperparameters on train only, with folds grouped by match.
    # Missing values are handled by the model itself.
    search = RandomizedSearchCV(
        HistGradientBoostingClassifier(random_state=42, early_stopping=False),
        parameters,
        n_iter=20,
        scoring="neg_log_loss",
        cv=GroupKFold(n_splits=3),
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    search.fit(X_train, y_train, groups=meta_train["match_id"])
    model = search.best_estimator_
    print("Best parameters:", search.best_params_)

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
                f"gbm_{feature_set}_{method}_{split}"
            )

    # Save the model together with its calibrators
    joblib.dump(
        {"model": model, "platt": platt, "isotonic": isotonic},
        MODELS / f"gbm_{feature_set}.joblib"
    )

    print(f"Completed: {feature_set}")

print("\nAll Gradient Boosting runs completed!")
