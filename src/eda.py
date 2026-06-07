"""
eda.py
Proper EDA — filter first, then analyze survivors only.

Flow:
  1. Auto-filter all 122 cols (low variance, high missing, correlation with TARGET)
  2. Domain override (force-keep known signal cols, force-drop noise)
  3. EDA only on the ~30-40 survivors
  4. Bureau + previous app overviews
  5. Save selected_features.txt for feature_engineering.py

Run: python src/eda.py
Outputs: outputs/eda/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os, sys

sys.path.append(os.path.dirname(__file__))
from load_data import load_all

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'eda')
os.makedirs(OUTPUT_DIR, exist_ok=True)

pd.set_option('display.max_columns', 100)
pd.set_option('display.float_format', lambda x: '%.3f' % x)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — AUTO-FILTER
# ══════════════════════════════════════════════════════════════════════════════

def auto_filter(app,
                missing_thresh=0.45,
                variance_thresh=0.99,
                corr_thresh=0.02):
    """
    Three sequential filters across all columns.
    Returns: keep (list), dropped (dict col→reason)
    """
    all_cols = [c for c in app.columns if c != 'TARGET']
    dropped  = {}

    # Filter 1: high missingness
    missing_pct = app[all_cols].isnull().mean()
    for c in all_cols:
        if missing_pct[c] > missing_thresh:
            dropped[c] = f'missing {missing_pct[c]*100:.0f}%'

    remaining = [c for c in all_cols if c not in dropped]

    # Filter 2: near-zero variance (all same values => no much signal for model)
    for c in remaining:
        top_freq = app[c].value_counts(normalize=True).iloc[0]
        if top_freq >= variance_thresh:
            dropped[c] = f'low variance (top value = {top_freq*100:.1f}%)'

    remaining = [c for c in remaining if c not in dropped]

    # Filter 3: low correlation with TARGET (numeric only)
    numeric = app[remaining].select_dtypes(include=[np.number]).columns.tolist()
    corr    = app[numeric + ['TARGET']].corr()['TARGET'].abs()
    for c in numeric:
        if corr.get(c, 0) < corr_thresh:
            dropped[c] = f'low corr with TARGET ({corr.get(c,0):.4f})'

    keep = [c for c in remaining if c not in dropped]
    return keep, dropped


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — DOMAIN OVERRIDE
# ══════════════════════════════════════════════════════════════════════════════

# Force-keep: analytically important regardless of filter results
FORCE_KEEP = [
    'DAYS_EMPLOYED',        # employment stability — has known anomaly (365243)
    'DAYS_BIRTH',           # age — fundamental credit risk factor
    'DAYS_REGISTRATION',    # identity stability signal
    'DAYS_ID_PUBLISH',      # how recently ID was updated
    'AMT_INCOME_TOTAL',     # income
    'AMT_CREDIT',           # loan amount
    'AMT_ANNUITY',          # monthly payment burden
    'NAME_INCOME_TYPE',     # employment category
    'NAME_EDUCATION_TYPE',  # education level
    'NAME_FAMILY_STATUS',   # family status
    'NAME_HOUSING_TYPE',    # housing stability
    'OCCUPATION_TYPE',      # job type
    'CNT_CHILDREN',         # dependents
    'CNT_FAM_MEMBERS',      # family size
    'EXT_SOURCE_1',         # third-party credit score (high missing but critical)
    'EXT_SOURCE_2',         # third-party credit score
    'EXT_SOURCE_3',         # third-party credit score
]

# Force-drop: identifiers or spurious cols
FORCE_DROP = [
    'SK_ID_CURR',
    'WEEKDAY_APPR_PROCESS_START',
    'HOUR_APPR_PROCESS_START',
]


def apply_domain_override(keep, dropped, app):
    print(f"\n{'─'*60}")
    print(f"  DOMAIN OVERRIDES")
    print(f"{'─'*60}")

    for c in FORCE_KEEP:
        if c in app.columns:
            if c in dropped:
                reason = dropped.pop(c)
                keep.append(c)
                print(f"  [FORCE KEEP] {c:<40} was dropped for: {reason}")
            elif c not in keep:
                keep.append(c)

    for c in FORCE_DROP:
        if c in keep:
            keep.remove(c)
            dropped[c] = 'forced drop — identifier or spurious'
            print(f"  [FORCE DROP] {c}")

    return keep, dropped


def print_filter_summary(keep, dropped):
    print(f"\n{'═'*60}")
    print(f"  FILTER SUMMARY")
    print(f"{'═'*60}")
    print(f"  Started  : {len(keep) + len(dropped)} columns")
    print(f"  Dropped  : {len(dropped)}")
    print(f"  Kept     : {len(keep)}")

    # Group dropped by reason type
    by_reason = {}
    for col, reason in dropped.items():
        key = reason.split('(')[0].strip()
        by_reason.setdefault(key, []).append((col, reason))

    print(f"\n  DROPPED:")
    for reason_type, cols in by_reason.items():
        print(f"\n    [{reason_type}]")
        for col, full_reason in cols:
            print(f"      {col:<45} {full_reason}")

    print(f"\n  SURVIVING COLUMNS:")
    for c in sorted(keep):
        print(f"    {c}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — EDA ON SURVIVORS ONLY
# ══════════════════════════════════════════════════════════════════════════════

def target_distribution(app):
    counts = app['TARGET'].value_counts()
    pct    = app['TARGET'].value_counts(normalize=True) * 100

    print(f"\n{'═'*60}")
    print(f"  TARGET DISTRIBUTION")
    print(f"{'═'*60}")
    print(f"  Good (0): {counts[0]:>8,}  ({pct[0]:.1f}%)")
    print(f"  Bad  (1): {counts[1]:>8,}  ({pct[1]:.1f}%)")
    print(f"  Imbalance ratio  : {counts[0]/counts[1]:.1f}:1")
    print(f"  scale_pos_weight : {counts[0]/counts[1]:.2f}  ← use in LightGBM")

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(['Good (Repaid)', 'Bad (Defaulted)'],
                  [counts[0], counts[1]],
                  color=['steelblue', 'tomato'], width=0.5)
    for bar, p in zip(bars, [pct[0], pct[1]]):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 1500,
                f'{p:.1f}%', ha='center', fontsize=11)
    ax.set_title('Target Distribution', fontsize=13)
    ax.set_ylabel('Count')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{int(x):,}'))
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'target_distribution.png'), dpi=150)
    plt.close()
    print(f"  → Saved: outputs/eda/target_distribution.png")


def missing_audit(app, keep):
    print(f"\n{'═'*60}")
    print(f"  MISSING VALUES — SURVIVORS ONLY")
    print(f"{'═'*60}")
    missing = app[keep].isnull().mean().sort_values(ascending=False)
    missing = missing[missing > 0]
    if missing.empty:
        print("  No missing values in surviving columns.")
        return
    df = pd.DataFrame({
        'missing_pct'  : (missing * 100).round(2),
        'missing_count': (missing * len(app)).astype(int)
    })
    print(df.to_string())


def correlation_with_target(app, keep):
    print(f"\n{'═'*60}")
    print(f"  CORRELATION WITH TARGET — NUMERIC SURVIVORS")
    print(f"{'═'*60}")
    numeric = app[keep].select_dtypes(include=[np.number]).columns.tolist()
    corr    = app[numeric + ['TARGET']].corr()['TARGET'].drop('TARGET').abs()
    corr    = corr.sort_values(ascending=False)
    print(pd.DataFrame({'|corr with TARGET|': corr.round(4)}).to_string())

    fig, ax = plt.subplots(figsize=(8, 6))
    corr.head(15).sort_values().plot(kind='barh', ax=ax, color='steelblue')
    ax.set_title('Top 15 Features — |Correlation with TARGET|', fontsize=12)
    ax.set_xlabel('|Pearson Correlation|')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_with_target.png'), dpi=150)
    plt.close()
    print(f"  → Saved: outputs/eda/correlation_with_target.png")


def anomaly_check(app, keep):
    """
    Detect sentinel/placeholder values in numeric survivors.
    Flags: value appears >0.5% of rows AND is >5 std deviations above mean.
    """
    print(f"\n{'═'*60}")
    print(f"  ANOMALY / SENTINEL VALUE CHECK")
    print(f"{'═'*60}")
    numeric = app[keep].select_dtypes(include=[np.number]).columns.tolist()
    found   = False

    for col in numeric:
        s         = app[col].dropna()
        if s.empty: continue
        col_max   = s.max()
        max_count = (s == col_max).sum()
        max_freq  = max_count / len(s)
        z_score   = (col_max - s.mean()) / (s.std() + 1e-9)

        if max_freq > 0.005 and z_score > 5:
            print(f"\n  ⚠  {col}")
            print(f"     Value    : {col_max}")
            print(f"     Appears  : {max_count:,} times ({max_freq*100:.1f}% of rows)")
            print(f"     Z-score  : {z_score:.1f}σ — likely a sentinel/placeholder")
            found = True

    if not found:
        print("  No obvious sentinel values detected.")


def plot_numeric_survivors(app, keep):
    """
    Per numeric survivor: distribution split by TARGET (good vs bad).
    Good=blue, Bad=red. One PNG per column.
    """
    numeric = app[keep].select_dtypes(include=[np.number]).columns.tolist()
    subdir  = os.path.join(OUTPUT_DIR, 'numeric_distributions')
    os.makedirs(subdir, exist_ok=True)

    print(f"\n{'═'*60}")
    print(f"  NUMERIC DISTRIBUTIONS — GOOD vs BAD")
    print(f"{'═'*60}")

    for col in numeric:
        good = app.loc[app['TARGET'] == 0, col].dropna()
        bad  = app.loc[app['TARGET'] == 1, col].dropna()

        print(f"\n  {col}")
        print(f"    Good — mean:{good.mean():>10.3f}  median:{good.median():>10.3f}"
              f"  missing:{app[col].isnull().mean()*100:.1f}%")
        print(f"    Bad  — mean:{bad.mean():>10.3f}  median:{bad.median():>10.3f}")

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(good, bins=50, alpha=0.6, color='steelblue',
                label=f'Good (n={len(good):,})', density=True)
        ax.hist(bad,  bins=50, alpha=0.6, color='tomato',
                label=f'Bad  (n={len(bad):,})',  density=True)
        ax.set_title(f'{col} — distribution by TARGET', fontsize=11)
        ax.set_xlabel(col)
        ax.set_ylabel('Density')
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(subdir, f'{col}.png'), dpi=120)
        plt.close()

    print(f"\n  → Saved {len(numeric)} plots to outputs/eda/numeric_distributions/")


def plot_categorical_survivors(app, keep):
    """
    Per categorical survivor: bad rate per category.
    More useful than raw counts for credit risk — shows which categories default more.
    """
    cat_cols = app[keep].select_dtypes(include=['object']).columns.tolist()
    subdir   = os.path.join(OUTPUT_DIR, 'categorical_badrates')
    os.makedirs(subdir, exist_ok=True)
    overall_bad_rate = app['TARGET'].mean() * 100

    print(f"\n{'═'*60}")
    print(f"  CATEGORICAL — BAD RATE BY CATEGORY")
    print(f"  (overall bad rate: {overall_bad_rate:.2f}%)")
    print(f"{'═'*60}")

    for col in cat_cols:
        stats = (app.groupby(col)['TARGET']
                   .agg(['mean', 'count'])
                   .reset_index()
                   .rename(columns={'mean': 'bad_rate', 'count': 'n'}))
        stats['bad_rate_pct'] = (stats['bad_rate'] * 100).round(2)
        stats = stats.sort_values('bad_rate_pct', ascending=False)

        print(f"\n  {col}")
        print(stats[[col, 'bad_rate_pct', 'n']].to_string(index=False))

        fig, ax = plt.subplots(figsize=(max(7, len(stats) * 1.2), 4))
        ax.bar(stats[col].astype(str), stats['bad_rate_pct'],
               color='steelblue', edgecolor='white')
        ax.axhline(overall_bad_rate, color='tomato',
                   linestyle='--', linewidth=1.5, label=f'Overall ({overall_bad_rate:.1f}%)')
        ax.set_title(f'{col} — Default Rate (%)', fontsize=11)
        ax.set_ylabel('Bad Rate (%)')
        ax.tick_params(axis='x', rotation=35)
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(subdir, f'{col}.png'), dpi=120)
        plt.close()

    print(f"\n  → Saved {len(cat_cols)} plots to outputs/eda/categorical_badrates/")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — BUREAU + PREVIOUS APP OVERVIEWS
# ══════════════════════════════════════════════════════════════════════════════

def bureau_overview(bureau):
    print(f"\n{'═'*60}")
    print(f"  BUREAU OVERVIEW")
    print(f"{'═'*60}")

    per_app = bureau.groupby('SK_ID_CURR').size()
    print(f"\n  Rows per applicant:")
    print(per_app.describe().to_string())
    print(f"\n  CREDIT_ACTIVE:")
    print(bureau['CREDIT_ACTIVE'].value_counts().to_string())
    print(f"\n  CREDIT_TYPE (top 8):")
    print(bureau['CREDIT_TYPE'].value_counts().head(8).to_string())
    print(f"\n  Missing values:")
    miss = (bureau.isnull().mean() * 100).round(2)
    print(miss[miss > 0].sort_values(ascending=False).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    bureau['CREDIT_ACTIVE'].value_counts().plot(
        kind='bar', ax=axes[0], color='steelblue', edgecolor='white')
    axes[0].set_title('Bureau — Credit Active Status')
    axes[0].tick_params(axis='x', rotation=30)
    per_app.clip(upper=30).hist(bins=30, ax=axes[1], color='steelblue', edgecolor='white')
    axes[1].set_title('Bureau Entries per Applicant')
    axes[1].set_xlabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'bureau_overview.png'), dpi=150)
    plt.close()
    print(f"  → Saved: outputs/eda/bureau_overview.png")


def prev_overview(prev):
    print(f"\n{'═'*60}")
    print(f"  PREVIOUS APPLICATION OVERVIEW")
    print(f"{'═'*60}")

    per_app = prev.groupby('SK_ID_CURR').size()
    print(f"\n  Rows per applicant:")
    print(per_app.describe().to_string())
    print(f"\n  NAME_CONTRACT_STATUS:")
    print(prev['NAME_CONTRACT_STATUS'].value_counts().to_string())
    print(f"\n  Missing values:")
    miss = (prev.isnull().mean() * 100).round(2)
    print(miss[miss > 0].sort_values(ascending=False).to_string())

    fig, ax = plt.subplots(figsize=(7, 4))
    prev['NAME_CONTRACT_STATUS'].value_counts().plot(
        kind='bar', ax=ax, color='steelblue', edgecolor='white')
    ax.set_title('Previous Application — Contract Status')
    ax.tick_params(axis='x', rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'prev_contract_status.png'), dpi=150)
    plt.close()
    print(f"  → Saved: outputs/eda/prev_contract_status.png")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — SAVE SELECTED FEATURES
# ══════════════════════════════════════════════════════════════════════════════

def save_selected_features(keep):
    path = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'selected_features.txt')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write("# Selected features from EDA filtering\n")
        f.write("# Used by feature_engineering.py\n\n")
        for c in sorted(keep):
            f.write(c + '\n')
    print(f"\n  → Saved selected_features.txt  ({len(keep)} features)")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("Loading data...")
    app, bureau, prev = load_all()

    # Step 1
    print("\nRunning auto-filter across all columns...")
    keep, dropped = auto_filter(app)

    # Step 2
    print("Applying domain overrides...")
    keep, dropped = apply_domain_override(keep, dropped, app)
    print_filter_summary(keep, dropped)

    # Step 3
    target_distribution(app)
    missing_audit(app, keep)
    correlation_with_target(app, keep)
    anomaly_check(app, keep)
    plot_numeric_survivors(app, keep)
    plot_categorical_survivors(app, keep)

    # Step 4
    bureau_overview(bureau)
    prev_overview(prev)

    # Step 5
    save_selected_features(keep)

    print(f"\n\nEDA complete.")
    print(f"  Plots    → outputs/eda/")
    print(f"  Features → outputs/selected_features.txt")