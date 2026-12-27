"""Create, validate, save, and load the grouped account train/validation/test split."""

import numpy as np
import pandas as pd

from .config import (
    ACCOUNTS_PATH,
    GROUND_TRUTH_PATH,
    SEED,
    SPLITS_PATH,
)


def _load_split_inputs() -> pd.DataFrame:
    """Merge account IDs with the group and abuse-label ground truth."""
    accounts = pd.read_csv(ACCOUNTS_PATH, usecols=["account_id", "true_label"])
    truth = pd.read_csv(GROUND_TRUTH_PATH, usecols=["account_id", "true_user_id", "abuse_label"])
    merged = accounts.merge(truth, on="account_id", validate="one_to_one")

    if len(merged) != len(accounts):
        raise AssertionError("Ground truth and accounts did not merge one-to-one")

    converted_label = merged["true_label"].map({"genuine": 0, "abusive": 1})
    if converted_label.isna().any():
        raise AssertionError("accounts.true_label contains unexpected values")
    if not converted_label.equals(merged["abuse_label"]):
        raise AssertionError("accounts.true_label disagrees with ground_truth.abuse_label")
    return merged


def create_grouped_split(seed: int = SEED) -> pd.DataFrame:
    """Create an approximately 70/15/15 grouped stratified account split."""
    data = _load_split_inputs()
    overall_positive_rate = data["abuse_label"].mean()
    rng = np.random.default_rng(seed)

    group_stats = (
        data.groupby("true_user_id", sort=False)["abuse_label"]
        .agg(["size", "sum"])
        .reset_index()
        .rename(columns={"size": "n_accounts", "sum": "n_abusive"})
    )

    def assign_groups(
        candidate_groups: pd.DataFrame,
        target_rows: int,
        target_positive_rate: float,
    ) -> set:
        """Greedily assign whole users while matching size and positive rate."""
        groups = candidate_groups.copy()
        groups["_random"] = rng.random(len(groups))
        groups = groups.sort_values(["_random"], kind="stable").reset_index(drop=True)

        chosen: set = set()
        chosen_rows = 0
        chosen_positives = 0
        for row in groups[["true_user_id", "n_accounts", "n_abusive"]].itertuples(
            index=False,
            name=None,
        ):
            true_user_id = str(row[0])
            size = int(row[1])
            positives = int(row[2])
            before = (
                ((chosen_rows - target_rows) / target_rows) ** 2
                + 2 * (
                    (
                        (chosen_positives / chosen_rows if chosen_rows else target_positive_rate)
                        - target_positive_rate
                    )
                    ** 2
                )
            )
            after_rows = chosen_rows + size
            after_positives = chosen_positives + positives
            after_rate = after_positives / after_rows
            after = (
                ((after_rows - target_rows) / target_rows) ** 2
                + 2 * (after_rate - target_positive_rate) ** 2
            )
            if after <= before or chosen_rows + size <= target_rows * 0.96:
                chosen.add(true_user_id)
                chosen_rows = after_rows
                chosen_positives = after_positives
            if chosen_rows >= target_rows:
                break
        return chosen

    test_users = assign_groups(
        group_stats,
        target_rows=int(round(len(data) * 0.15)),
        target_positive_rate=overall_positive_rate,
    )

    remaining_stats = group_stats[
        ~group_stats["true_user_id"].isin(test_users)
    ].copy()
    val_users = assign_groups(
        remaining_stats,
        target_rows=int(round(len(data) * 0.15)),
        target_positive_rate=overall_positive_rate,
    )

    split_by_account = data["true_user_id"].map(
        lambda user: (
            "test" if user in test_users
            else "val" if user in val_users
            else "train"
        )
    )

    split = data[["account_id", "true_user_id", "abuse_label"]].copy()
    split["split"] = split_by_account
    split = split.loc[:, ["account_id", "split", "true_user_id", "abuse_label"]]

    assert_split(split)
    return split


def assert_split(split: pd.DataFrame) -> None:
    """Fail loudly for leakage, missing assignments, or unstable abuse rates."""
    required = {"account_id", "split", "true_user_id", "abuse_label"}
    if set(split.columns) != required:
        raise AssertionError(f"Split columns must be exactly {sorted(required)}")
    if split["account_id"].duplicated().any():
        raise AssertionError("Duplicate account IDs in split")
    if split["split"].isna().any():
        raise AssertionError("Some accounts have no split assignment")

    locations = split.groupby("true_user_id")["split"].nunique()
    if (locations != 1).any():
        crossing_users = locations[locations != 1].index.tolist()[:10]
        raise AssertionError(
            f"true_user_id appears in multiple splits: {crossing_users}"
        )

    split_counts = split["split"].value_counts()
    expected = {"train", "val", "test"}
    if set(split_counts.index) != expected:
        raise AssertionError(f"Missing split: found {set(split_counts.index)}")

    rates = split.groupby("split")["abuse_label"].mean()
    overall = split["abuse_label"].mean()
    spread = rates.max() - rates.min()
    if spread > 0.05:
        raise AssertionError(
            f"Abuse-rate spread across splits is too large: {spread:.3f}; rates={rates.to_dict()}"
        )

    account_rates = split_counts.reindex(["train", "val", "test"]) / len(split)
    print("Split account counts:")
    print(split_counts.reindex(["train", "val", "test"]).to_string())
    print("\nSplit account ratios:")
    print(account_rates.round(4).to_string())
    print("\nAbuse rates:")
    print(rates.reindex(["train", "val", "test"]).round(4).to_string())
    print(f"Overall abuse rate: {overall:.4f}")
    print("No true_user_id appears in more than one split.")


def save_split(split: pd.DataFrame | None = None) -> pd.DataFrame:
    """Create or reuse a split and save it to disk."""
    if split is None:
        split = create_grouped_split()
    assert_split(split)
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(SPLITS_PATH, index=False)
    print(f"Saved split: {SPLITS_PATH}")
    return split


def load_split(path: str | None = None) -> pd.DataFrame:
    """Load a previously saved split and rerun all isolation assertions."""
    split_path = SPLITS_PATH if path is None else type(SPLITS_PATH)(path)
    split = pd.read_csv(split_path)
    assert_split(split)
    return split
