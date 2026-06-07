"""
feature_engineering.py
Transforms raw data into a clean, modeling-ready table.

Flow:
  1. Load selected features from EDA output
  2. Clean application_train (anomalies, DAYS→YEARS, imputation)
  3. Engineer ratio features
  4. Aggregate bureau → one row per applicant
  5. Aggregate previous_application → one row per applicant
  6. Merge everything
  7. Train/test split FIRST — before any encoding
  8. WOE encode categoricals (fit on train only, apply to both)
  9. Compute IV — rank features by predictive power
  10. Save train/test + IV table

Run: python src/feature_engineering.py
Outputs:
  outputs/train.csv
  outputs/test.csv
  outputs/iv_table.csv
"""

import pandas as pd
import numpy as np
import os, sys

sys.path.append(os.path.dirname(__file__))
from load_data import load_all

OUTPUT_DIR   = os.path.join(os.path.dirname(__file__), '..', 'outputs')
FEATURES_PATH = os.path.join(OUTPUT_DIR, 'selected_features.txt')
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def print_section(title):
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")


def load_selected_features():
    with open(FEATURES_PATH) as f:
        features = [
            line.strip() for line in f
            if line.strip() and not line.startswith('#')
        ]
    print(f"  Loaded {len(features)} selected features from EDA")
    return features


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — CLEAN APPLICATION TRAIN
# ══════════════════════════════════════════════════════════════════════════════

def clean_application(app, selected_features):
    print_section("STEP 1 — CLEAN APPLICATION TRAIN")

    cols_to_keep = ['SK_ID_CURR', 'TARGET'] + [
        f for f in selected_features if f in app.columns
    ]
    df = app[cols_to_keep].copy()
    print(f"  Shape after feature selection: {df.shape}")

    # ── DAYS_EMPLOYED anomaly ──────────────────────────────────────────────
    SENTINEL = 365243
    n_anomaly = (df['DAYS_EMPLOYED'] == SENTINEL).sum()
    df['DAYS_EMPLOYED_ANOMALY'] = (df['DAYS_EMPLOYED'] == SENTINEL).astype(int)
    df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(SENTINEL, np.nan)
    print(f"\n  DAYS_EMPLOYED anomaly: {n_anomaly:,} rows flagged, replaced with NaN")

    # ── Convert DAYS_* to YEARS_* ──────────────────────────────────────────
    days_cols = [
        'DAYS_BIRTH', 'DAYS_EMPLOYED', 'DAYS_REGISTRATION',
        'DAYS_ID_PUBLISH', 'DAYS_LAST_PHONE_CHANGE'
    ]
    for col in days_cols:
        if col in df.columns:
            df[col.replace('DAYS_', 'YEARS_')] = np.abs(df[col]) / 365.25
            df.drop(columns=[col], inplace=True)
    print(f"  Converted DAYS_* → YEARS_* (absolute, in years)")

    # ── Flag OCCUPATION missing before imputing ────────────────────────────
    df['OCCUPATION_UNKNOWN'] = df['OCCUPATION_TYPE'].isnull().astype(int)

    # ── Impute numeric: median ─────────────────────────────────────────────
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in ['SK_ID_CURR', 'TARGET']
    ]
    for col in numeric_cols:
        n_miss = df[col].isnull().sum()
        if n_miss > 0:
            med = df[col].median()
            df[col] = df[col].fillna(med)
            print(f"  Imputed {col:<40} median={med:.3f}  ({n_miss:,} rows)")

    # ── Impute categorical: mode ───────────────────────────────────────────
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    for col in cat_cols:
        n_miss = df[col].isnull().sum()
        if n_miss > 0:
            mode = df[col].mode()[0]
            df[col] = df[col].fillna(mode)
            print(f"  Imputed {col:<40} mode='{mode}'  ({n_miss:,} rows)")

    # ── Encode binary and ordinal cols now (not affected by leakage) ───────
    # These have a natural fixed mapping — no target information used
    binary_map = {
        'CODE_GENDER':        {'M': 1, 'F': 0, 'XNA': 0},
        'FLAG_OWN_CAR':       {'Y': 1, 'N': 0},
        'FLAG_OWN_REALTY':    {'Y': 1, 'N': 0},
        'NAME_CONTRACT_TYPE': {'Cash loans': 1, 'Revolving loans': 0},
    }
    for col, mapping in binary_map.items():
        if col in df.columns:
            df[col] = df[col].map(mapping).fillna(0).astype(int)

    edu_order = {
        'Lower secondary':               1,
        'Secondary / secondary special': 2,
        'Incomplete higher':             3,
        'Higher education':              4,
        'Academic degree':               5,
    }
    if 'NAME_EDUCATION_TYPE' in df.columns:
        df['NAME_EDUCATION_TYPE'] = (df['NAME_EDUCATION_TYPE']
                                       .map(edu_order).fillna(2).astype(int))

    print(f"\n  Binary + ordinal encoding applied (no target info used)")
    print(f"  Shape after cleaning: {df.shape}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — ENGINEER RATIO FEATURES
# ══════════════════════════════════════════════════════════════════════════════

def engineer_ratios(df):
    print_section("STEP 2 — ENGINEER RATIO FEATURES")

    df['RATIO_ANNUITY_TO_INCOME']  = df['AMT_ANNUITY']  / (df['AMT_INCOME_TOTAL'] + 1)
    df['RATIO_CREDIT_TO_INCOME']   = df['AMT_CREDIT']   / (df['AMT_INCOME_TOTAL'] + 1)
    df['RATIO_CREDIT_TO_GOODS']    = df['AMT_CREDIT']   / (df['AMT_GOODS_PRICE']  + 1)
    df['INCOME_PER_PERSON']        = df['AMT_INCOME_TOTAL'] / (df['CNT_FAM_MEMBERS'] + 1)
    df['EXT_SOURCE_MEAN']          = df[['EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3']].mean(axis=1)
    df['EXT_SOURCE_MIN']           = df[['EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3']].min(axis=1)
    df['CHILDREN_RATIO']           = df['CNT_CHILDREN'] / (df['CNT_FAM_MEMBERS'] + 1)

    if 'YEARS_EMPLOYED' in df.columns and 'YEARS_BIRTH' in df.columns:
        df['EMPLOYMENT_TO_AGE_RATIO'] = df['YEARS_EMPLOYED'] / (df['YEARS_BIRTH'] + 1)

    engineered = [c for c in df.columns if c.startswith('RATIO_') or
                  c in ['INCOME_PER_PERSON','EXT_SOURCE_MEAN','EXT_SOURCE_MIN',
                         'CHILDREN_RATIO','EMPLOYMENT_TO_AGE_RATIO']]
    print(f"  Engineered {len(engineered)} ratio features: {engineered}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — AGGREGATE BUREAU
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_bureau(bureau):
    print_section("STEP 3 — AGGREGATE BUREAU")

    usable = ['SK_ID_CURR','CREDIT_ACTIVE','CREDIT_DAY_OVERDUE',
              'AMT_CREDIT_SUM','AMT_CREDIT_SUM_DEBT','AMT_CREDIT_SUM_OVERDUE',
              'DAYS_CREDIT','CNT_CREDIT_PROLONG']
    b = bureau[[c for c in usable if c in bureau.columns]].copy()

    agg = b.groupby('SK_ID_CURR').agg(
        BUREAU_LOAN_COUNT        = ('CREDIT_ACTIVE', 'count'),
        BUREAU_ACTIVE_COUNT      = ('CREDIT_ACTIVE', lambda x: (x=='Active').sum()),
        BUREAU_CLOSED_COUNT      = ('CREDIT_ACTIVE', lambda x: (x=='Closed').sum()),
        BUREAU_BAD_DEBT_COUNT    = ('CREDIT_ACTIVE', lambda x: (x=='Bad debt').sum()),
        BUREAU_MAX_DAYS_OVERDUE  = ('CREDIT_DAY_OVERDUE', 'max'),
        BUREAU_MEAN_DAYS_OVERDUE = ('CREDIT_DAY_OVERDUE', 'mean'),
        BUREAU_TOTAL_OVERDUE_AMT = ('AMT_CREDIT_SUM_OVERDUE', 'sum'),
        BUREAU_TOTAL_DEBT        = ('AMT_CREDIT_SUM_DEBT', 'sum'),
        BUREAU_TOTAL_CREDIT      = ('AMT_CREDIT_SUM', 'sum'),
        BUREAU_DAYS_CREDIT_MAX   = ('DAYS_CREDIT', 'max'),
        BUREAU_DAYS_CREDIT_MEAN  = ('DAYS_CREDIT', 'mean'),
        BUREAU_TOTAL_PROLONGED   = ('CNT_CREDIT_PROLONG', 'sum'),
    ).reset_index()

    agg['BUREAU_ACTIVE_RATIO']    = agg['BUREAU_ACTIVE_COUNT'] / (agg['BUREAU_LOAN_COUNT'] + 1)
    agg['BUREAU_DEBT_TO_CREDIT']  = agg['BUREAU_TOTAL_DEBT']   / (agg['BUREAU_TOTAL_CREDIT'] + 1)

    print(f"  Bureau: {agg.shape[1]-1} features for {agg.shape[0]:,} applicants")
    return agg


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — AGGREGATE PREVIOUS APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_previous(prev):
    print_section("STEP 4 — AGGREGATE PREVIOUS APPLICATION")

    usable = ['SK_ID_CURR','NAME_CONTRACT_STATUS','AMT_APPLICATION',
              'AMT_CREDIT','DAYS_DECISION','CNT_PAYMENT']
    p = prev[[c for c in usable if c in prev.columns]].copy()

    agg = p.groupby('SK_ID_CURR').agg(
        PREV_TOTAL_COUNT          = ('NAME_CONTRACT_STATUS', 'count'),
        PREV_APPROVED_COUNT       = ('NAME_CONTRACT_STATUS', lambda x: (x=='Approved').sum()),
        PREV_REFUSED_COUNT        = ('NAME_CONTRACT_STATUS', lambda x: (x=='Refused').sum()),
        PREV_CANCELED_COUNT       = ('NAME_CONTRACT_STATUS', lambda x: (x=='Canceled').sum()),
        PREV_AMT_APPLICATION_MEAN = ('AMT_APPLICATION', 'mean'),
        PREV_AMT_APPLICATION_MAX  = ('AMT_APPLICATION', 'max'),
        PREV_AMT_CREDIT_MEAN      = ('AMT_CREDIT', 'mean'),
        PREV_DAYS_DECISION_MAX    = ('DAYS_DECISION', 'max'),
        PREV_DAYS_DECISION_MEAN   = ('DAYS_DECISION', 'mean'),
        PREV_CNT_PAYMENT_MEAN     = ('CNT_PAYMENT', 'mean'),
    ).reset_index()

    agg['PREV_APPROVAL_RATE']               = agg['PREV_APPROVED_COUNT'] / (agg['PREV_TOTAL_COUNT'] + 1)
    agg['PREV_REFUSAL_RATE']                = agg['PREV_REFUSED_COUNT']  / (agg['PREV_TOTAL_COUNT'] + 1)
    agg['PREV_CREDIT_TO_APPLICATION_RATIO'] = agg['PREV_AMT_CREDIT_MEAN'] / (agg['PREV_AMT_APPLICATION_MEAN'] + 1)

    print(f"  Previous: {agg.shape[1]-1} features for {agg.shape[0]:,} applicants")
    return agg


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — MERGE
# ══════════════════════════════════════════════════════════════════════════════

def merge_all(app_clean, bureau_agg, prev_agg):
    print_section("STEP 5 — MERGE ALL TABLES")

    df = app_clean.copy()
    df = df.merge(bureau_agg, on='SK_ID_CURR', how='left')
    df = df.merge(prev_agg,   on='SK_ID_CURR', how='left')

    bureau_cols = [c for c in bureau_agg.columns if c != 'SK_ID_CURR']
    prev_cols   = [c for c in prev_agg.columns   if c != 'SK_ID_CURR']
    df[bureau_cols] = df[bureau_cols].fillna(0)
    df[prev_cols]   = df[prev_cols].fillna(0)

    print(f"  Final shape: {df.shape}")
    print(f"  Missing values: {df.isnull().sum().sum()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — TRAIN / TEST SPLIT
# Must happen BEFORE WOE encoding to prevent leakage
# ══════════════════════════════════════════════════════════════════════════════

def split(df, test_size=0.2, random_state=42):
    print_section("STEP 6 — TRAIN / TEST SPLIT")

    from sklearn.model_selection import train_test_split
    train, test = train_test_split(
        df, test_size=test_size, random_state=random_state,
        stratify=df['TARGET']   # preserve 8.1% bad rate in both splits
    )
    train = train.reset_index(drop=True)
    test  = test.reset_index(drop=True)

    print(f"  Train: {train.shape}  —  bad rate: {train['TARGET'].mean()*100:.1f}%")
    print(f"  Test:  {test.shape}   —  bad rate: {test['TARGET'].mean()*100:.1f}%")
    print(f"  stratify=TARGET → bad rate preserved in both splits")
    return train, test


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — WOE ENCODING
#
# What WOE does:
#   For each category in a column:
#     WOE = ln( %Good in category / %Bad in category )
#   Positive WOE = safer than average
#   Negative WOE = riskier than average
#
# Information Value (IV):
#   IV = Σ (%Good - %Bad) × WOE   across all categories
#   Measures overall predictive power of the feature
#
# Leakage prevention:
#   WOE mapping is computed on TRAIN only
#   Then applied to TEST using the same mapping
#   Categories unseen in train get WOE = 0 (neutral)
# ══════════════════════════════════════════════════════════════════════════════

def compute_woe_iv(series, target, epsilon=0.001):
    """
    Compute WOE and IV for a single categorical column.
    epsilon avoids log(0) for categories with all good or all bad.

    Returns:
      woe_map : dict {category → WOE value}
      iv      : float, Information Value for this feature
    """
    total_good = (target == 0).sum()
    total_bad  = (target == 1).sum()

    woe_map = {}
    iv      = 0.0

    for category in series.unique():
        mask        = series == category
        n_good      = ((target == 0) & mask).sum()
        n_bad       = ((target == 1) & mask).sum()

        pct_good    = (n_good + epsilon) / (total_good + epsilon)
        pct_bad     = (n_bad  + epsilon) / (total_bad  + epsilon)

        woe         = np.log(pct_good / pct_bad)
        iv         += (pct_good - pct_bad) * woe
        woe_map[category] = woe

    return woe_map, iv


def woe_encode(train, test, cat_cols):
    """
    Fit WOE on train, apply to train and test.
    Returns encoded train, encoded test, and IV table.
    """
    print_section("STEP 7 — WOE ENCODING")
    print(f"  Categorical columns to encode: {cat_cols}")
    print(f"\n  {'Column':<35} {'IV':>8}  {'Strength'}")
    print(f"  {'─'*55}")

    iv_records  = []
    woe_mappings = {}

    for col in cat_cols:
        woe_map, iv = compute_woe_iv(train[col], train['TARGET'])
        woe_mappings[col] = woe_map

        # IV strength label (standard credit risk thresholds)
        if   iv < 0.02:  strength = 'Useless'
        elif iv < 0.1:   strength = 'Weak'
        elif iv < 0.3:   strength = 'Medium'
        else:            strength = 'Strong'

        print(f"  {col:<35} {iv:>8.4f}  {strength}")
        iv_records.append({'feature': col, 'iv': round(iv, 4), 'strength': strength})

        # Apply to train
        train[col] = train[col].map(woe_map).fillna(0)

        # Apply to test — use same mapping, unseen categories → 0 (neutral)
        test[col]  = test[col].map(woe_map).fillna(0)

    iv_table = pd.DataFrame(iv_records).sort_values('iv', ascending=False).reset_index(drop=True)
    return train, test, iv_table


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 — COMPUTE IV FOR ALL FEATURES (numeric too)
# ══════════════════════════════════════════════════════════════════════════════

def compute_numeric_iv(train, feature_cols, n_bins=10):
    """
    For numeric features: bin into deciles, then compute WOE/IV per bin.
    Gives a unified IV ranking across all features.
    """
    print_section("STEP 8 — IV RANKING — ALL FEATURES")

    records = []
    for col in feature_cols:
        try:
            binned = pd.qcut(train[col], q=n_bins, duplicates='drop')
            _, iv  = compute_woe_iv(binned, train['TARGET'])
        except Exception:
            iv = 0.0

        if   iv < 0.02:  strength = 'Useless'
        elif iv < 0.1:   strength = 'Weak'
        elif iv < 0.3:   strength = 'Medium'
        else:            strength = 'Strong'

        records.append({'feature': col, 'iv': round(iv, 4), 'strength': strength})

    iv_all = (pd.DataFrame(records)
                .sort_values('iv', ascending=False)
                .reset_index(drop=True))

    print(f"\n  {'Rank':<6} {'Feature':<45} {'IV':>8}  Strength")
    print(f"  {'─'*70}")
    for i, row in iv_all.iterrows():
        print(f"  {i+1:<6} {row['feature']:<45} {row['iv']:>8.4f}  {row['strength']}")

    return iv_all


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 — SAVE
# ══════════════════════════════════════════════════════════════════════════════

def save_all(train, test, iv_table):
    print_section("STEP 9 — SAVING OUTPUTS")

    train.to_csv(os.path.join(OUTPUT_DIR, 'train.csv'), index=False)
    test.to_csv( os.path.join(OUTPUT_DIR, 'test.csv'),  index=False)
    iv_table.to_csv(os.path.join(OUTPUT_DIR, 'iv_table.csv'), index=False)

    feature_cols = [c for c in train.columns if c not in ['SK_ID_CURR', 'TARGET']]

    print(f"  train.csv     : {train.shape}")
    print(f"  test.csv      : {test.shape}")
    print(f"  iv_table.csv  : {iv_table.shape[0]} features ranked")
    print(f"  Total features: {len(feature_cols)}")
    print(f"\n  Feature breakdown:")
    print(f"    Application base + engineered : {len([c for c in feature_cols if not c.startswith(('BUREAU_','PREV_'))])}")
    print(f"    Bureau aggregated             : {len([c for c in feature_cols if c.startswith('BUREAU_')])}")
    print(f"    Previous app aggregated       : {len([c for c in feature_cols if c.startswith('PREV_')])}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    # Check if already processed
    if (os.path.exists(os.path.join(OUTPUT_DIR, 'train.csv')) and
        os.path.exists(os.path.join(OUTPUT_DIR, 'test.csv'))):
        print("train.csv and test.csv already exist.")
        print("Delete them to rerun feature engineering.")
        sys.exit(0)

    print("Loading data...")
    app, bureau, prev = load_all()

    selected_features = load_selected_features()

    # Steps 1-5: clean, engineer, aggregate, merge
    df         = clean_application(app, selected_features)
    df         = engineer_ratios(df)
    bureau_agg = aggregate_bureau(bureau)
    prev_agg   = aggregate_previous(prev)
    df         = merge_all(df, bureau_agg, prev_agg)

    # Step 6: split BEFORE encoding
    train, test = split(df)

    # Step 7: WOE encode categoricals
    # Only columns still object dtype at this point
    cat_cols = train.select_dtypes(include=['object']).columns.tolist()
    cat_cols = [c for c in cat_cols if c not in ['SK_ID_CURR']]
    train, test, iv_cat = woe_encode(train, test, cat_cols)

    # Step 8: IV for all features (numeric + already-encoded)
    feature_cols = [c for c in train.columns if c not in ['SK_ID_CURR', 'TARGET']]
    iv_all = compute_numeric_iv(train, feature_cols)

    # Step 9: save
    save_all(train, test, iv_all)

    print(f"\nFeature engineering complete.")
    print(f"Next step: python src/model.py")