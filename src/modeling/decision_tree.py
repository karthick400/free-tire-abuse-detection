"""Train and evaluate Decision Tree models for Feature Sets A and B."""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from .config import DECISION_TREE_MODEL_PATH, SEED
from .evaluate import append_metrics, binary_metrics, plot_confusion_matrix, select_thresholds
from .features import assert_no_forbidden_columns


def make_decision_tree_pipeline(
    feature_frame: pd.DataFrame,
) -> Pipeline:
    """Build a training-fitted numerical/categorical preprocessing pipeline."""
    numeric_columns = feature_frame.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()
    categorical_columns = [
        column
        for column in feature_frame.columns
        if column not in numeric_columns
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="missing",
        )),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            class_weight="balanced",
            random_state=SEED,
        )),
    ])


def train_decision_trees(
    set_a: pd.DataFrame,
    set_b: pd.DataFrame,
    split: pd.DataFrame,
) -> tuple[list[dict], dict[str, object]]:
    """Tune and evaluate Decision Trees on Set A and Set B."""
    assert_no_forbidden_columns(set_a)
    assert_no_forbidden_columns(set_b)

    split = split.set_index("account_id")
    param_grid = {
        "classifier__max_depth": [3, 5, 7, 10, None],
        "classifier__min_samples_leaf": [1, 5, 20, 50],
        "classifier__ccp_alpha": [0.0, 1e-4, 1e-3, 1e-2],
    }
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )
    rows = []
    fitted = {}

    for feature_set_name, feature_frame in (
        ("A", set_a),
        ("B", set_b),
    ):
        if not split.index.isin(feature_frame.index).all():
            raise AssertionError("Every split account must exist in the feature matrix")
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

        pipeline = make_decision_tree_pipeline(X_train)
        search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train, groups=train_groups)

        val_score = search.predict_proba(X_val)[:, 1]
        thresholds = select_thresholds(y_val.to_numpy(), val_score)

        for threshold_rule, threshold in thresholds.items():
            test_score = search.predict_proba(X_test)[:, 1]
            metrics = binary_metrics(
                y_test.to_numpy(),
                test_score,
                threshold,
            )
            row = {
                "model": "DecisionTree",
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
            }
            rows.append(row)

            test_pred = (test_score >= threshold).astype(int)
            plot_confusion_matrix(
                y_test.to_numpy(),
                test_pred,
                f"Decision Tree Set {feature_set_name} - {threshold_rule}",
                DECISION_TREE_MODEL_PATH.parent.parent
                / "reports"
                / "figures"
                / "ml"
                / f"decision_tree_set{feature_set_name}_{threshold_rule}_confusion.png",
            )

        fitted[f"Set {feature_set_name}"] = search

    append_metrics(rows)
    return rows, fitted


def save_decision_trees(fitted: dict[str, object]) -> None:
    """Save Decision Tree search estimators."""
    DECISION_TREE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, DECISION_TREE_MODEL_PATH)
