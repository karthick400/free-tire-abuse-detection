"""Train and evaluate XGBoost models for Feature Sets A and B."""

import joblib
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from .config import SEED, XGBOOST_MODEL_PATH
from .evaluate import append_metrics, binary_metrics, plot_confusion_matrix, select_thresholds
from .features import assert_no_forbidden_columns


def make_xgboost_pipeline(feature_frame: pd.DataFrame) -> Pipeline:
    """Build an XGBoost pipeline while preserving numeric NaNs."""
    numeric_columns = feature_frame.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()
    categorical_columns = [
        column
        for column in feature_frame.columns
        if column not in numeric_columns
    ]

    preprocessor = ColumnTransformer([
        ("numeric", "passthrough", numeric_columns),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="constant",
                    fill_value="missing",
                )),
                ("one_hot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_columns,
        ),
    ])

    classifier = XGBClassifier(
        objective="binary:logistic",
        tree_method="hist",
        eval_metric="aucpr",
        random_state=SEED,
        n_jobs=-1,
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def train_xgboost(
    set_a: pd.DataFrame,
    set_b: pd.DataFrame,
    split: pd.DataFrame,
    n_iter: int = 30,
) -> tuple[list[dict], dict[str, Pipeline]]:
    """Tune and evaluate XGBoost on Set A and Set B."""
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1")

    assert_no_forbidden_columns(set_a)
    assert_no_forbidden_columns(set_b)

    split = split.set_index("account_id")
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )
    param_distributions = {
        "classifier__n_estimators": randint(100, 401),
        "classifier__max_depth": randint(3, 9),
        "classifier__learning_rate": uniform(0.02, 0.28),
        "classifier__subsample": uniform(0.7, 0.3),
        "classifier__colsample_bytree": uniform(0.7, 0.3),
        "classifier__min_child_weight": uniform(1.0, 9.0),
        "classifier__reg_lambda": uniform(0.0, 5.0),
    }

    rows = []
    fitted: dict[str, Pipeline] = {}
    for feature_set_name, feature_frame in (
        ("A", set_a),
        ("B", set_b),
    ):
        X = feature_frame.loc[split.index]
        y = split["abuse_label"].astype(int)
        groups = split["true_user_id"]

        train_mask = split["split"].eq("train")
        val_mask = split["split"].eq("val")
        test_mask = split["split"].eq("test")
        X_train, y_train = X.loc[train_mask], y.loc[train_mask]
        X_val, y_val = X.loc[val_mask], y.loc[val_mask]
        X_test, y_test = X.loc[test_mask], y.loc[test_mask]
        train_groups = groups.loc[train_mask]

        negative_count = int((y_train == 0).sum())
        positive_count = int((y_train == 1).sum())
        scale_pos_weight = negative_count / positive_count

        pipeline = make_xgboost_pipeline(X_train)
        pipeline.set_params(
            classifier__scale_pos_weight=scale_pos_weight,
        )
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            random_state=SEED,
            refit=True,
        )
        search.fit(
            X_train,
            y_train,
            groups=train_groups,
        )

        best_estimator = search.best_estimator_
        if not isinstance(best_estimator, Pipeline):
            raise TypeError("RandomizedSearchCV returned an unexpected estimator type")
        preprocessor = best_estimator.named_steps["preprocessor"]
        X_val_processed = preprocessor.transform(X_val)
        X_train_processed = preprocessor.transform(X_train)

        tuned_parameters = {
            key.removeprefix("classifier__"): value
            for key, value in search.best_params_.items()
        }

        final_classifier = XGBClassifier(
            objective="binary:logistic",
            tree_method="hist",
            eval_metric="aucpr",
            random_state=SEED,
            n_jobs=-1,
            early_stopping_rounds=20,
            scale_pos_weight=scale_pos_weight,
            **tuned_parameters,
        )
        final_classifier.fit(
            X_train_processed,
            y_train,
            eval_set=[(X_val_processed, y_val)],
            verbose=False,
        )

        fitted_estimator = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", final_classifier),
        ])
        val_score = fitted_estimator.predict_proba(X_val)[:, 1]
        thresholds = select_thresholds(y_val.to_numpy(), val_score)

        for threshold_rule, threshold in thresholds.items():
            test_score = fitted_estimator.predict_proba(X_test)[:, 1]
            metrics = binary_metrics(
                y_test.to_numpy(),
                test_score,
                threshold,
            )
            rows.append({
                "model": "XGBoost",
                "feature_set": feature_set_name,
                "threshold_rule": threshold_rule,
                "threshold": threshold,
                "split": "test",
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "fpr": metrics["fpr"],
                "balanced_accuracy": metrics["balanced_accuracy"],
            })
            test_pred = (test_score >= threshold).astype(int)
            plot_confusion_matrix(
                y_test.to_numpy(),
                test_pred,
                f"XGBoost Set {feature_set_name} - {threshold_rule}",
                XGBOOST_MODEL_PATH.parent.parent
                / "reports"
                / "figures"
                / "ml"
                / f"xgboost_set{feature_set_name}_{threshold_rule}_confusion.png",
            )

        fitted[f"Set {feature_set_name}"] = fitted_estimator

    append_metrics(rows)
    return rows, fitted


def save_xgboost_models(fitted: dict[str, Pipeline]) -> None:
    """Save fitted XGBoost pipelines."""
    XGBOOST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, XGBOOST_MODEL_PATH.with_suffix(".pkl"))
    preferred = fitted.get("Set B")
    if preferred is None:
        preferred = next(iter(fitted.values()), None)
    if preferred is not None:
        preferred.named_steps["classifier"].save_model(str(XGBOOST_MODEL_PATH))
