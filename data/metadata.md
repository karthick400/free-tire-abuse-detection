# Dataset Metadata - Free-Tier Multi-Account Abuse (Synthetic)

## 1. Overview

| Item | Value |
|---|---|
| Purpose | Detect people who create several accounts to stay on a SaaS free tier |
| Type | Fully synthetic, multi-table, reproducible |
| Random seed | 42 |
| Generated on | 2026-12-10 04:49:04 |
| Observation window | 2026-01-01 00:00:00 to 2026-11-30 23:59:59 (UTC, simulated) |
| Free-tier quota | 100 units per account |
| Accounts | 7,000 = 5,600 genuine (80%) + 1,400 abusive (20%) - simulation targets, not real prevalence |
| Underlying users | 5,722 (abusive users own 2-6 accounts; genuine own 1-2) |
| Intended use | EDA, feature engineering, traditional ML, account-linkage and graph models (GraphSAGE, GAT, HGT) |

## 2. Files

| File | Rows | Columns | Grain | Primary key | Description |
|---|---|---|---|---|---|
| accounts.csv | 7,000 | 14 | one row per account | account_id | Observable account registration data. The model input table (true_label is the target). |
| users.csv | 5,722 | 7 | one row per underlying person | true_user_id | GROUND TRUTH. Who really owns the accounts. Evaluation only. |
| devices.csv | 8,539 | 10 | one row per simulated device | device_id | Browser/device attributes. A device can be used by several accounts. |
| networks.csv | 7,304 | 8 | one row per simulated network | network_id | Network context (home, hostel, office, mobile, public Wi-Fi, VPN/data centre). IPs are synthetic (100.64.0.0/10). |
| account_activity.csv | 236,172 | 13 | one row per event | event_id | Event log: signup, login, logout, feature access and free-quota usage. |
| relationships.csv | 29,162 | 10 | one row per observed link | relationship_id | Graph edges aggregated from the event log: account-device, account-network, device-network. No ownership edges. |
| ground_truth.csv | 7,000 | 4 | one row per account | account_id | GROUND TRUTH. Labels and owner mapping. Target creation and evaluation only. |

## 3. How the tables link

```
accounts.account_id  <--  account_activity.account_id
devices.device_id     <--  account_activity.device_id
networks.network_id   <--  account_activity.network_id
relationships (account->device, account->network, device->network) are aggregated from account_activity
ground_truth.account_id -> accounts.account_id ;  ground_truth.true_user_id -> users.true_user_id
```

There is deliberately NO account-account edge and NO ownership edge in relationships.csv, so the graph cannot leak the answer.

## 4. Column dictionary

### accounts.csv

| Column | Type | Missing % | Unique | Role | Description |
|---|---|---|---|---|---|
| account_id | string/datetime | 0.0 | 7,000 | ID | Unique account ID (ACC000001...), assigned in signup order |
| email_address | string/datetime | 0.0 | 7,000 | Identifier | Synthetic email address (Faker). Derive features from it; do not use the raw string |
| email_pattern_score | float | 1.0 | 148 | Feature | Highest text similarity (0-1) of this email's local part to other addresses with the same first letters |
| email_domain | string/datetime | 0.0 | 92 | Feature | Domain of the email address |
| email_domain_type | string/datetime | 0.0 | 5 | Feature | common / business / education / privacy / disposable |
| signup_timestamp | string/datetime | 0.0 | 7,000 | Feature (derive hour, weekday, gaps) | Account registration time (UTC, simulated) |
| email_verified | boolean | 0.0 | 2 | Feature | Whether the email was verified |
| account_status | string/datetime | 0.0 | 3 | Use with caution (outcome-like) | active / inactive / suspended |
| subscription_plan | string/datetime | 0.0 | 3 | Use with caution (outcome-like) | free / pro / team |
| signup_source | string/datetime | 3.0 | 5 | Feature | organic / referral / campaign / partner / social |
| country | string/datetime | 0.0 | 6 | Feature | Account country (ISO code) |
| language | string/datetime | 2.0 | 8 | Feature | Account language |
| timezone | string/datetime | 3.0 | 6 | Feature | Account time zone |
| true_label | string/datetime | 0.0 | 2 | TARGET / ground truth - never a feature | genuine or abusive |

### users.csv

| Column | Type | Missing % | Unique | Role | Description |
|---|---|---|---|---|---|
| true_user_id | string/datetime | 0.0 | 5,722 | Ground truth | Underlying person ID |
| user_type | string/datetime | 0.0 | 2 | Ground truth | genuine / abusive |
| account_count | integer | 0.0 | 6 | Ground truth | Number of accounts this person owns |
| first_seen | string/datetime | 0.0 | 5,722 | Ground truth | First account creation time |
| last_seen | string/datetime | 0.0 | 5,721 | Ground truth | Last observed activity |
| primary_country | string/datetime | 0.0 | 6 | Ground truth | Person's main country |
| primary_device_id | string/datetime | 4.0 | 5,492 | Ground truth | Most used device (observed) |

### devices.csv

| Column | Type | Missing % | Unique | Role | Description |
|---|---|---|---|---|---|
| device_id | string/datetime | 0.0 | 8,539 | ID | Unique device ID |
| operating_system | string/datetime | 0.0 | 5 | Feature | Windows / Android / iOS / macOS / Linux |
| browser | string/datetime | 0.0 | 4 | Feature | Chrome / Edge / Firefox / Safari |
| browser_version | float | 4.01 | 13 | Feature | Browser version |
| device_type | string/datetime | 0.0 | 3 | Feature | mobile / desktop / tablet |
| screen_resolution | string/datetime | 3.0 | 15 | Feature | Screen size |
| language | string/datetime | 2.0 | 8 | Feature | Browser language |
| timezone | string/datetime | 0.0 | 6 | Feature | Device time zone |
| cookie_id | string/datetime | 2.49 | 8,326 | Linking key | Synthetic cookie identifier |
| device_fingerprint | string/datetime | 1.0 | 7,407 | Linking key (noisy) | Hash of device configuration; about 20% have no per-device randomness, so different devices can collide |

### networks.csv

| Column | Type | Missing % | Unique | Role | Description |
|---|---|---|---|---|---|
| network_id | string/datetime | 0.0 | 7,304 | ID | Unique network ID |
| network_type | string/datetime | 0.0 | 6 | Feature | Residential / Campus / Corporate / Mobile / Public Wi-Fi / Data centre |
| ip_address | string/datetime | 1.0 | 7,231 | Linking key | Synthetic IP from 100.64.0.0/10 (reserved shared space) |
| subnet_id | string/datetime | 1.51 | 3,201 | Linking key | Synthetic /24 subnet ID |
| isp_category | string/datetime | 3.0 | 6 | Feature | Broadband / Education network / Enterprise / Mobile carrier / Public hotspot / Hosting provider |
| country | string/datetime | 2.0 | 7 | Feature | Network country |
| vpn_proxy_flag | string/datetime | 2.0 | 2 | Feature | VPN/proxy indicated (imperfect: some exits unflagged, some false flags) |
| hosting_provider_flag | boolean | 0.0 | 2 | Feature | Looks like hosting infrastructure |

### account_activity.csv

| Column | Type | Missing % | Unique | Role | Description |
|---|---|---|---|---|---|
| event_id | string/datetime | 0.0 | 236,172 | ID | Unique event ID |
| account_id | string/datetime | 0.0 | 7,000 | Foreign key -> accounts | Account that produced the event |
| event_timestamp | string/datetime | 0.0 | 233,757 | Feature (aggregate) | Event time (UTC, simulated) |
| event_type | string/datetime | 0.0 | 5 | Feature (aggregate) | signup / login / logout / quota_usage / feature_access |
| session_id | string/datetime | 0.0 | 59,547 | ID | Session identifier |
| device_id | string/datetime | 1.46 | 7,656 | Foreign key -> devices | Device used (can be missing) |
| network_id | string/datetime | 2.43 | 5,852 | Foreign key -> networks | Network used (can be missing) |
| session_duration_seconds | float | 3.88 | 2,827 | Feature (aggregate) | Session length |
| feature_used | string/datetime | 48.96 | 7 | Feature (aggregate) | Product feature touched |
| quota_consumed | integer | 0.0 | 80 | Feature (aggregate) | Free-quota units consumed by this event |
| quota_remaining | float | 1.94 | 101 | Feature (aggregate) | Units left after the event (starts at 100) |
| login_success | string/datetime | 76.79 | 2 | Feature (aggregate) | True/False for login events only |
| event_source | string/datetime | 0.97 | 3 | Feature (aggregate) | web / mobile / api |

### relationships.csv

| Column | Type | Missing % | Unique | Role | Description |
|---|---|---|---|---|---|
| relationship_id | string/datetime | 0.0 | 29,162 | ID | Unique edge ID |
| source_type | string/datetime | 0.0 | 2 | Graph | account / device |
| source_id | string/datetime | 0.0 | 14,654 | Graph | Source entity ID |
| target_type | string/datetime | 0.0 | 2 | Graph | device / network |
| target_id | string/datetime | 0.0 | 13,508 | Graph | Target entity ID |
| relationship_type | string/datetime | 0.0 | 3 | Graph | uses_device / connects_from_network / device_seen_on_network |
| first_seen | string/datetime | 0.0 | 11,655 | Graph edge feature | First observation |
| last_seen | string/datetime | 0.0 | 11,902 | Graph edge feature | Last observation |
| interaction_count | integer | 0.0 | 182 | Graph edge feature | Number of events behind the edge |
| relationship_strength | float | 0.0 | 736 | Graph edge feature | Simulated strength 0-1 |

### ground_truth.csv

| Column | Type | Missing % | Unique | Role | Description |
|---|---|---|---|---|---|
| account_id | string/datetime | 0.0 | 7,000 | Ground truth key | Account ID |
| true_user_id | string/datetime | 0.0 | 5,722 | Ground truth - never a feature or edge | Real owner of the account |
| abuse_label | integer | 0.0 | 2 | TARGET | 0 genuine, 1 abusive |
| abuse_group_id | string/datetime | 92.97 | 54 | Ground truth - never a feature | Coordinated abuse group (abusive only, ~22% of abusive users) |

## 5. Class distribution and overlap

| Label | Accounts | Share |
|---|---|---|
| genuine | 5,600 | 80% |
| abusive | 1,400 | 20% |

Share of accounts sharing a device: genuine 13.0%, abusive 58.4%. Sharing a network: genuine 60.1%, abusive 78.4%. The classes overlap, so no single signal separates them.

## 6. Simulation assumptions

- Targets: 5,600 genuine (80%) and 1,400 abusive (20%) accounts - simulation targets, NOT real-world prevalence.
- Genuine users own 1 account (94%) or 2 (6%, personal + work); abusive users own 2-6 accounts.
- Genuine contexts: solo home, household (2-4 users share one network), hostel/campus, office, mobile-only.
- Abusers follow one of three styles (obvious 40%, mixed 30%, stealth 30%) with per-user random reuse probabilities.
- ~22% of abusive users belong to coordinated groups (2-4 users) that sometimes share one infrastructure network.
- Abusers create the next account after the previous account's free quota is (mostly) exhausted; gaps range from minutes to days.
- IPs come from 100.64.0.0/10 (reserved shared address space); emails/names are Faker output, no real people.
- ~20% of device fingerprints have no per-device entropy, so different devices with common configs collide.
- ~30% of abusers use shared hostel/office/public networks; genuine users also use VPN exits and shared lab devices.
- relationships.csv holds only observed account-device, account-network and device-network links aggregated from the event log; no account-account or ownership edges.

## 7. Missing-value strategy

- **accounts**: signup_source 3%, language 2%, timezone 3%, email_pattern_score 1% (random MCAR)
- **devices**: browser_version 4%, screen_resolution 3%, cookie_id 2.5%, language 2%, device_fingerprint 1%
- **networks**: isp_category 3%, country 2%, subnet_id 1.5%, ip_address 1%, vpn_proxy_flag 2%
- **account_activity**: non-signup events only: device_id 1.5%, network_id 2.5%, session_duration_seconds 4%, quota_remaining 2%, event_source 1%
- **users**: primary_device_id 4%
- **never_masked**: primary keys, foreign keys (except event device/network as above), timestamps, true_label, ground_truth.csv

## 8. Leakage and usage rules

- ~0.4% of activity rows are duplicated log lines (new event_id, same content); de-duplicate on (account_id, event_timestamp, session_id, event_type) before summing quota_consumed, otherwise ~35 accounts exceed 100 units.
- Never use true_label, ground_truth.csv, users.csv, true_user_id or abuse_group_id as model features.
- account_status and subscription_plan are mildly label-correlated outcome-style columns; consider excluding them.
- Split train/test by true_user_id (grouped) or by time to avoid leakage between linked accounts.
- accounts.csv contains no ownership columns (true_user_id and seq are removed); ownership exists only in ground_truth.csv and users.csv.

## 9. Known limitations

- Synthetic: models trained here learn this generator's rules; results do NOT prove real-world detection performance.
- Behaviour is simplified (single quota type, no payments, no content features, no referral edges).
- Missingness is random (MCAR); real logs usually have structured missingness.
- Abuse prevalence of 20% and the abuser style mix are assumptions, not measured values.

## 10. Reproduce

```
pip install -r requirements.txt
python -m src.data_generation.run_generation
python -m src.data_generation.build_metadata_doc
```