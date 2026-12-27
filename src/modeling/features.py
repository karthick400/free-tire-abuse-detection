"""Build leak-safe tabular feature sets for account abuse classification."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    ACCOUNTS_PATH,
    DEVICES_PATH,
    FEATURES_SET_A_PATH,
    FEATURES_SET_B_PATH,
    FORBIDDEN_FEATURE_COLUMNS,
    INCLUDE_OUTCOME_COLUMNS,
    NETWORKS_PATH,
    RELATIONSHIPS_PATH,
)


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a project CSV and validate that it exists."""
    if not path.exists():
        raise FileNotFoundError(f"Required data file not found: {path}")
    return pd.read_csv(path)


def _primary_links(accounts: pd.DataFrame, relationships: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select the strongest observed device and network relationship per account."""
    relationships = relationships.copy()
    relationships["last_seen"] = pd.to_datetime(relationships["last_seen"], errors="coerce")

    def primary_for(kind: str, id_column: str) -> pd.DataFrame:
        rows = relationships[
            relationships["relationship_type"].eq(kind)
            & relationships["source_id"].isin(accounts["account_id"])
        ].copy()
        rows = rows.rename(columns={"source_id": "account_id", "target_id": id_column})
        rows = rows.sort_values(
            ["account_id", "interaction_count", "last_seen"],
            ascending=[True, False, False],
        )
        return rows.drop_duplicates("account_id", keep="first")[
            ["account_id", id_column]
        ].set_index("account_id")

    return primary_for("uses_device", "primary_device_id"), primary_for(
        "connects_from_network", "primary_network_id"
    )


def _count_links(accounts: pd.DataFrame, relationships: pd.DataFrame) -> pd.DataFrame:
    """Count all device and network relationships for each account."""
    return pd.DataFrame({
        "n_devices": relationships[
            relationships["relationship_type"].eq("uses_device")
        ].groupby("source_id").size(),
        "n_networks": relationships[
            relationships["relationship_type"].eq("connects_from_network")
        ].groupby("source_id").size(),
    }).rename_axis("account_id").reindex(accounts["account_id"]).fillna(0).reset_index()


def _country_from_timezone(timezone: pd.Series) -> pd.Series:
    """Best-effort country derivation for IANA timezone names."""
    country_by_zone = {
        "Asia/Kolkata": "IN",
        "Asia/Dubai": "AE",
        "Asia/Singapore": "SG",
        "America/New_York": "US",
        "America/Los_Angeles": "US",
        "Europe/London": "GB",
        "Europe/Berlin": "DE",
    }
    zones = timezone.where(timezone.notna(), None)
    return zones.map(country_by_zone)


def build_set_a(
    include_outcome_columns: bool = INCLUDE_OUTCOME_COLUMNS,
) -> pd.DataFrame:
    """Build Feature Set A from account attributes and primary device/network links."""
    accounts = _read_csv(ACCOUNTS_PATH)
    devices = _read_csv(DEVICES_PATH)
    networks = _read_csv(NETWORKS_PATH)
    relationships = _read_csv(RELATIONSHIPS_PATH)

    if not {"account_id", "email_address", "signup_timestamp"}.issubset(accounts.columns):
        raise ValueError("accounts.csv is missing required columns")

    primary_devices, primary_networks = _primary_links(accounts, relationships)
    link_counts = _count_links(accounts, relationships)

    frame = accounts.set_index("account_id").copy()
    frame = frame.join(primary_devices).join(primary_networks)
    frame = frame.join(link_counts.set_index("account_id"))

    frame["has_device"] = frame["primary_device_id"].notna().astype("int8")
    frame["has_network"] = frame["primary_network_id"].notna().astype("int8")

    frame = frame.join(
        devices.set_index("device_id").add_prefix("device_"),
        on="primary_device_id",
    )
    frame = frame.join(
        networks.set_index("network_id").add_prefix("network_"),
        on="primary_network_id",
    )

    email = frame["email_address"].fillna("").astype(str)
    local_part = email.str.split("@", n=1).str[0]
    frame["email_local_length"] = local_part.str.len()
    frame["email_digit_count"] = local_part.str.count(r"\d")
    frame["email_ends_with_digit"] = local_part.str[-1:].str.isdigit().fillna(False).astype("int8")
    frame["email_dot_count"] = local_part.str.count(r"\.")
    frame["email_underscore_count"] = local_part.str.count(r"_")
    frame["is_disposable_domain"] = (
        frame["email_domain_type"].astype("string").str.lower().eq("disposable")
    ).astype("int8")

    signup = pd.to_datetime(frame["signup_timestamp"], errors="coerce")
    frame["signup_hour"] = signup.dt.hour
    frame["signup_weekday"] = signup.dt.weekday
    frame["signup_is_weekend"] = signup.dt.weekday.isin([5, 6]).astype("int8")

    browser_version = pd.to_numeric(frame["device_browser_version"], errors="coerce")
    frame["device_browser_major"] = np.floor(browser_version)

    frame["country_network_mismatch"] = (
        frame["country"].notna()
        & frame["network_country"].notna()
        & frame["country"].ne(frame["network_country"])
    ).astype("int8")
    frame["timezone_device_mismatch"] = (
        frame["timezone"].notna()
        & frame["device_timezone"].notna()
        & frame["timezone"].ne(frame["device_timezone"])
    ).astype("int8")
    frame["language_device_mismatch"] = (
        frame["language"].notna()
        & frame["device_language"].notna()
        & frame["language"].ne(frame["device_language"])
    ).astype("int8")

    device_timezone_country = _country_from_timezone(frame["device_timezone"])
    frame["country_device_timezone_mismatch"] = (
        frame["country"].notna()
        & device_timezone_country.notna()
        & frame["country"].ne(device_timezone_country)
    ).astype("int8")
    frame["vpn_and_hosting"] = (
        frame["network_vpn_proxy_flag"].fillna(False).astype(bool)
        & frame["network_hosting_provider_flag"].fillna(False).astype(bool)
    ).astype("int8")
    frame["network_vpn_proxy_flag"] = frame[
        "network_vpn_proxy_flag"
    ].map({True: 1.0, False: 0.0}).astype("float64")
    frame["network_hosting_provider_flag"] = frame[
        "network_hosting_provider_flag"
    ].map({True: 1.0, False: 0.0}).astype("float64")

    frame["email_verified"] = frame["email_verified"].fillna(False).astype(bool).astype("int8")

    columns = [
        "email_pattern_score",
        "email_domain_type",
        "email_verified",
        "signup_source",
        "country",
        "language",
        "timezone",
        "signup_hour",
        "signup_weekday",
        "signup_is_weekend",
        "email_local_length",
        "email_digit_count",
        "email_ends_with_digit",
        "email_dot_count",
        "email_underscore_count",
        "is_disposable_domain",
        "n_devices",
        "n_networks",
        "has_device",
        "has_network",
        "device_operating_system",
        "device_browser",
        "device_browser_major",
        "device_device_type",
        "device_screen_resolution",
        "device_language",
        "device_timezone",
        "network_network_type",
        "network_isp_category",
        "network_vpn_proxy_flag",
        "network_hosting_provider_flag",
        "network_country",
        "country_network_mismatch",
        "timezone_device_mismatch",
        "language_device_mismatch",
        "country_device_timezone_mismatch",
        "vpn_and_hosting",
    ]
    if include_outcome_columns:
        columns.extend(["account_status", "subscription_plan"])

    features = frame.loc[:, columns].copy()
    assert not set(features.columns).intersection(FORBIDDEN_FEATURE_COLUMNS)
    assert features.index.is_unique
    features.index.name = "account_id"
    return features


def build_set_b(
    set_a: pd.DataFrame | None = None,
    include_outcome_columns: bool = INCLUDE_OUTCOME_COLUMNS,
) -> pd.DataFrame:
    """Build Feature Set B by adding label-free sharing-neighbourhood counts."""
    if set_a is None:
        set_a = build_set_a(include_outcome_columns=include_outcome_columns)

    accounts = _read_csv(ACCOUNTS_PATH).set_index("account_id")
    devices = _read_csv(DEVICES_PATH).set_index("device_id")
    networks = _read_csv(NETWORKS_PATH).set_index("network_id")
    relationships = _read_csv(RELATIONSHIPS_PATH)
    primary_devices, primary_networks = _primary_links(accounts.reset_index(), relationships)

    device_links = primary_devices.join(devices, on="primary_device_id")
    network_links = primary_networks.join(networks, on="primary_network_id")
    neighbor_table = device_links.join(network_links, how="outer")

    frame = set_a.join(
        neighbor_table[[col for col in neighbor_table.columns if col in {
            "primary_device_id", "primary_network_id", "cookie_id",
            "device_fingerprint", "subnet_id",
        }]],
        how="left",
    )

    frame["accounts_per_device"] = frame["primary_device_id"].map(
        neighbor_table["primary_device_id"].value_counts()
    ).fillna(0).astype("int16")
    frame["accounts_per_network"] = frame["primary_network_id"].map(
        neighbor_table["primary_network_id"].value_counts()
    ).fillna(0).astype("int16")
    account_subnets = neighbor_table["primary_network_id"].map(networks["subnet_id"])
    frame["accounts_per_subnet"] = (
        account_subnets.reindex(frame.index)
        .map(account_subnets.value_counts())
        .fillna(0)
        .astype("int16")
    )

    frame["accounts_sharing_device_fingerprint"] = frame["device_fingerprint"].map(
        neighbor_table["device_fingerprint"].value_counts()
    ).fillna(0).astype("int16")
    frame["accounts_sharing_cookie_id"] = frame["cookie_id"].map(
        neighbor_table["cookie_id"].value_counts()
    ).fillna(0).astype("int16")

    email = accounts["email_address"].fillna("").astype(str)
    local = email.str.split("@", n=1).str[0]
    prefix = local.str[:4].str.lower()
    prefix_counts = prefix.value_counts()
    frame["accounts_with_similar_email_prefix"] = (
        prefix.reindex(frame.index).map(prefix_counts).fillna(0).astype("int16")
    )

    disposable = accounts["email_domain_type"].astype("string").str.lower().eq("disposable")
    disposable_share = {}
    for key, members in prefix.groupby(prefix).groups.items():
        members = pd.Index(members)
        disposable_share[key] = disposable.reindex(members).fillna(False).mean()
    frame["share_of_prefix_neighbors_disposable"] = (
        prefix.reindex(frame.index).map(disposable_share).fillna(0.0)
    )

    frame = frame.drop(columns=[
        "primary_device_id", "primary_network_id", "cookie_id",
        "device_fingerprint", "subnet_id",
    ], errors="ignore")
    assert not set(frame.columns).intersection(FORBIDDEN_FEATURE_COLUMNS)
    return frame


def assert_no_forbidden_columns(features: pd.DataFrame) -> None:
    """Fail loudly if forbidden identifiers or targets enter a feature matrix."""
    forbidden = sorted(set(features.columns).intersection(FORBIDDEN_FEATURE_COLUMNS))
    if forbidden:
        raise AssertionError(f"Forbidden feature columns detected: {forbidden}")


def save_feature_sets(
    set_a: pd.DataFrame | None = None,
    set_b: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build, validate, and save both feature sets."""
    set_a = build_set_a(INCLUDE_OUTCOME_COLUMNS) if set_a is None else set_a
    set_b = build_set_b(set_a, INCLUDE_OUTCOME_COLUMNS) if set_b is None else set_b
    assert_no_forbidden_columns(set_a)
    assert_no_forbidden_columns(set_b)
    set_a.to_csv(FEATURES_SET_A_PATH)
    set_b.to_csv(FEATURES_SET_B_PATH)
    print(f"Saved Feature Set A: {FEATURES_SET_A_PATH} ({set_a.shape})")
    print(f"Saved Feature Set B: {FEATURES_SET_B_PATH} ({set_b.shape})")
    return set_a, set_b
