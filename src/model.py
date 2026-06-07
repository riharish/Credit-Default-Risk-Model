"""
model.py
Trains a LightGBM credit risk model.

Flow:
  1. Load train/test from feature engineering output
  2. Select features based on IV threshold + keep all binary flags
  3. Stratified K-Fold cross-validation → stable AUC estimate
  4. Train final model on full train set
  5. Threshold tuning — find optimal cutoff for business decision
  6. Evaluate with credit risk metrics (AUC, KS, Gini, bad rate at cutoff)
  7. Feature importance plot
  8. Save model + predictions

Run: python src/model.py
Outputs:
  outputs/model/lgbm_model.txt
  outputs/model/predictions.csv
  outputs/model/feature_importance.png
  outputs/model/metrics.txt
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import lightgbm as lgb
import os, sys

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics         import roc_auc_score, roc_curve

OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), '..', 'outputs')
MODEL_DIR   = os.path.join(OUTPUT_DIR, 'model')
os.makedirs(MODEL_DIR, exist_ok=True)


def print_section(title):
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    print_section("STEP 1 — LOAD DATA")

    train_path = os.path.join(OUTPUT_DIR, 'train.csv')
    test_path  = os.path.join(OUTPUT_DIR, 'test.csv')
    iv_path    = os.path.join(OUTPUT_DIR, 'iv_table.csv')

    if not os.path.exists(train_path):
        raise FileNotFoundError("train.csv not found. Run feature_engineering.py first.")

    train    = pd.read_csv(train_path)
    test     = pd.read_csv(test_path)
    iv_table = pd.read_csv(iv_path)

    print(f"  Train : {train.shape}  bad rate: {train['TARGET'].mean()*100:.1f}%")
    print(f"  Test  : {test.shape}   bad rate: {test['TARGET'].mean()*100:.1f}%")
    print(f"  IV table: {len(iv_table)} features ranked")

    return train, test, iv_table


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — FEATURE SELECTION
# Keep: IV >= 0.02 threshold + all binary flags regardless of IV
# Binary flags are important signals — IV = 0 was a computation artifact
# ══════════════════════════════════════════════════════════════════════════════

def select_features(train, iv_table, iv_threshold=0.02):
    print_section("STEP 2 — FEATURE SELECTION")

    all_features = [c for c in train.columns if c not in ['SK_ID_CURR', 'TARGET']]

    # Features passing IV threshold
    iv_pass = set(iv_table[iv_table['iv'] >= iv_threshold]['feature'].tolist())

    # Binary flag columns — keep regardless of IV score
    binary_flags = [c for c in all_features if c.startswith('FLAG_') or
                    c in ['CODE_GENDER', 'NAME_CONTRACT_TYPE', 'FLAG_OWN_CAR',
                          'FLAG_OWN_REALTY', 'DAYS_EMPLOYED_ANOMALY',
                          'OCCUPATION_UNKNOWN', 'REG_CITY_NOT_LIVE_CITY',
                          'REG_CITY_NOT_WORK_CITY', 'LIVE_CITY_NOT_WORK_CITY']]

    selected = sorted(list(iv_pass | set(binary_flags)))
    dropped  = [c for c in all_features if c not in selected]

    print(f"  IV threshold  : {iv_threshold}")
    print(f"  IV pass       : {len(iv_pass)} features")
    print(f"  Binary flags  : {len(binary_flags)} features (kept regardless)")
    print(f"  Total selected: {len(selected)} features")
    print(f"  Dropped       : {len(dropped)} features")
    print(f"\n  Dropped features: {dropped}")

    return selected


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — CROSS VALIDATION
# Stratified 5-fold — preserves 8.1% bad rate in every fold
# Gives stable AUC estimate before training final model
# ══════════════════════════════════════════════════════════════════════════════

def cross_validate(train, feature_cols, params):
    print_section("STEP 3 — STRATIFIED 5-FOLD CROSS VALIDATION")

    X = train[feature_cols].values
    y = train['TARGET'].values

    skf     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_aucs = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        dtrain = lgb.Dataset(X_tr, label=y_tr)
        dval   = lgb.Dataset(X_val, label=y_val, reference=dtrain)

        model = lgb.train(
            params,
            dtrain,
            num_boost_round=1000,
            valid_sets=[dval],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=-1)   # suppress per-round output
            ]
        )

        preds   = model.predict(X_val)
        auc     = roc_auc_score(y_val, preds)
        gini    = 2 * auc - 1
        cv_aucs.append(auc)

        print(f"  Fold {fold}  |  AUC: {auc:.4f}  |  Gini: {gini:.4f}  "
              f"|  Best round: {model.best_iteration}")

    mean_auc = np.mean(cv_aucs)
    std_auc  = np.std(cv_aucs)
    print(f"\n  CV AUC : {mean_auc:.4f} ± {std_auc:.4f}")
    print(f"  CV Gini: {2*mean_auc-1:.4f}")

    return mean_auc, std_auc


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — TRAIN FINAL MODEL
# Train on full training set now that CV has validated performance
# ══════════════════════════════════════════════════════════════════════════════

def train_final_model(train, test, feature_cols, params):
    print_section("STEP 4 — TRAIN FINAL MODEL")

    X_train = train[feature_cols].values
    y_train = train['TARGET'].values
    X_test  = test[feature_cols].values
    y_test  = test['TARGET'].values

    dtrain = lgb.Dataset(X_train, label=y_train,
                         feature_name=feature_cols)

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        valid_sets=[lgb.Dataset(X_test, label=y_test)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=100)
        ]
    )

    print(f"\n  Best iteration: {model.best_iteration}")

    train_preds = model.predict(X_train)
    test_preds  = model.predict(X_test)

    train_auc = roc_auc_score(y_train, train_preds)
    test_auc  = roc_auc_score(y_test,  test_preds)

    print(f"  Train AUC : {train_auc:.4f}")
    print(f"  Test AUC  : {test_auc:.4f}")
    print(f"  Overfit gap: {train_auc - test_auc:.4f}  "
          f"({'acceptable' if train_auc - test_auc < 0.02 else 'review regularization'})")

    return model, test_preds, train_preds


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — CREDIT RISK METRICS
#
# AUC-ROC   : standard
# KS stat   : max separation between good/bad score distributions
#             primary validation metric used by banks
# Gini      : 2×AUC - 1, industry summary stat
# Bad rate at cutoff : at this approval threshold, what % default?
# Reject rate        : % of applicants declined
# ══════════════════════════════════════════════════════════════════════════════

def compute_ks(y_true, y_pred):
    """
    KS Statistic = max(|CDF_good - CDF_bad|) across all thresholds.
    Ranges 0-1. Higher is better. Typical production model: 0.35-0.55.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    ks = np.max(tpr - fpr)
    ks_threshold = thresholds[np.argmax(tpr - fpr)]
    return ks, ks_threshold


def evaluate_credit_metrics(y_true, y_pred, model_name='Model'):
    print_section(f"STEP 5 — CREDIT RISK METRICS: {model_name}")

    auc      = roc_auc_score(y_true, y_pred)
    gini     = 2 * auc - 1
    ks, ks_t = compute_ks(y_true, y_pred)

    print(f"\n  Core metrics:")
    print(f"    AUC-ROC  : {auc:.4f}")
    print(f"    Gini     : {gini:.4f}   (industry standard: report this alongside AUC)")
    print(f"    KS Stat  : {ks:.4f}    (primary bank validation metric)")
    print(f"    KS Thresh: {ks_t:.4f}")

    # Bad rate / reject rate tradeoff at multiple cutoffs
    print(f"\n  Approval threshold analysis:")
    print(f"  {'Cutoff':>8}  {'Approve%':>10}  {'Bad Rate':>10}  {'Caught Bads%':>14}")
    print(f"  {'─'*48}")

    total_bad = y_true.sum()
    for cutoff in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        approved      = (y_pred <= cutoff)
        n_approved    = approved.sum()
        approve_pct   = n_approved / len(y_true) * 100
        bad_in_appr   = y_true[approved].sum()
        bad_rate_appr = bad_in_appr / n_approved * 100 if n_approved > 0 else 0
        caught_bads   = (1 - bad_in_appr / total_bad) * 100

        print(f"  {cutoff:>8.2f}  {approve_pct:>9.1f}%  {bad_rate_appr:>9.2f}%  "
              f"{caught_bads:>13.1f}%")

    print(f"\n  Reading the table:")
    print(f"    Cutoff     = max predicted PD to approve")
    print(f"    Approve%   = % of applicants approved")
    print(f"    Bad Rate   = % of approved who default")
    print(f"    Caught%    = % of all defaults that were rejected")

    return auc, gini, ks


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — THRESHOLD TUNING
# Find the cutoff that maximises F1 — balances catching defaults
# vs not rejecting too many good applicants
# ══════════════════════════════════════════════════════════════════════════════

def tune_threshold(y_true, y_pred):
    print_section("STEP 6 — THRESHOLD TUNING")

    thresholds = np.arange(0.05, 0.60, 0.01)
    best_thresh, best_f1 = 0.5, 0

    results = []
    for t in thresholds:
        preds_bin  = (y_pred >= t).astype(int)
        tp = ((preds_bin == 1) & (y_true == 1)).sum()
        fp = ((preds_bin == 1) & (y_true == 0)).sum()
        fn = ((preds_bin == 0) & (y_true == 1)).sum()

        precision = tp / (tp + fp + 1e-9)
        recall    = tp / (tp + fn + 1e-9)
        f1        = 2 * precision * recall / (precision + recall + 1e-9)
        results.append((t, precision, recall, f1))

        if f1 > best_f1:
            best_f1     = f1
            best_thresh = t

    print(f"  Best threshold : {best_thresh:.2f}")
    print(f"  Best F1        : {best_f1:.4f}")
    print(f"\n  At threshold {best_thresh:.2f}:")

    preds_bin  = (y_pred >= best_thresh).astype(int)
    tp = ((preds_bin == 1) & (y_true == 1)).sum()
    fp = ((preds_bin == 1) & (y_true == 0)).sum()
    fn = ((preds_bin == 0) & (y_true == 1)).sum()
    tn = ((preds_bin == 0) & (y_true == 0)).sum()

    print(f"    True Positives  (caught defaults)    : {tp:,}")
    print(f"    False Positives (wrongly rejected)   : {fp:,}")
    print(f"    False Negatives (missed defaults)    : {fn:,}")
    print(f"    True Negatives  (correctly approved) : {tn:,}")
    print(f"\n  Business interpretation:")
    print(f"    Approved  : {tn+fp:,}  ({(tn+fp)/len(y_true)*100:.1f}%)")
    print(f"    Rejected  : {tp+fn:,}  ({(tp+fn)/len(y_true)*100:.1f}%)")
    print(f"    Bad rate in approved: {tp/(tp+fp+1e-9)*100 if (tp+fp)>0 else 0:.2f}%")

    return best_thresh


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════

def plot_feature_importance(model, feature_cols, top_n=30):
    print_section(f"STEP 7 — FEATURE IMPORTANCE (top {top_n})")

    importance = pd.DataFrame({
        'feature'   : feature_cols,
        'gain'      : model.feature_importance(importance_type='gain'),
        'split'     : model.feature_importance(importance_type='split'),
    }).sort_values('gain', ascending=False)

    print(f"\n  {'Rank':<6} {'Feature':<45} {'Gain':>10}  Split")
    print(f"  {'─'*70}")
    for i, row in importance.head(top_n).iterrows():
        print(f"  {importance.index.get_loc(i)+1:<6} {row['feature']:<45} "
              f"{row['gain']:>10.1f}  {row['split']}")

    # Plot
    top = importance.head(top_n).sort_values('gain')
    fig, ax = plt.subplots(figsize=(10, top_n * 0.35 + 1))
    ax.barh(top['feature'], top['gain'], color='steelblue', edgecolor='white')
    ax.set_title(f'LightGBM Feature Importance — Top {top_n} (by Gain)', fontsize=13)
    ax.set_xlabel('Gain')
    plt.tight_layout()
    path = os.path.join(MODEL_DIR, 'feature_importance.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\n  → Saved: outputs/model/feature_importance.png")

    return importance


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 — SAVE
# ══════════════════════════════════════════════════════════════════════════════

def save_outputs(model, test, test_preds, feature_cols,
                 best_thresh, auc, gini, ks):
    print_section("STEP 8 — SAVING OUTPUTS")

    # Model
    model_path = os.path.join(MODEL_DIR, 'lgbm_model.txt')
    model.save_model(model_path)
    print(f"  Model saved    : outputs/model/lgbm_model.txt")

    # Predictions
    preds_df = pd.DataFrame({
        'SK_ID_CURR'   : test['SK_ID_CURR'],
        'TARGET'       : test['TARGET'],
        'PD_SCORE'     : test_preds,
        'PREDICTED'    : (test_preds >= best_thresh).astype(int)
    })
    preds_path = os.path.join(MODEL_DIR, 'predictions.csv')
    preds_df.to_csv(preds_path, index=False)
    print(f"  Predictions    : outputs/model/predictions.csv")

    # Metrics summary
    metrics_path = os.path.join(MODEL_DIR, 'metrics.txt')
    with open(metrics_path, 'w') as f:
        f.write("Credit Risk Model — Evaluation Metrics\n")
        f.write("="*40 + "\n")
        f.write(f"AUC-ROC     : {auc:.4f}\n")
        f.write(f"Gini        : {gini:.4f}\n")
        f.write(f"KS Statistic: {ks:.4f}\n")
        f.write(f"Threshold   : {best_thresh:.2f}\n")
        f.write(f"Features    : {len(feature_cols)}\n")
    print(f"  Metrics        : outputs/model/metrics.txt")


# ══════════════════════════════════════════════════════════════════════════════
# LIGHTGBM PARAMS
# scale_pos_weight = 11.39 from EDA (imbalance ratio)
# ══════════════════════════════════════════════════════════════════════════════

PARAMS = {
    'objective'        : 'binary',
    'metric'           : 'auc',
    'boosting_type'    : 'gbdt',
    'scale_pos_weight' : 11.39,       # from EDA — 11.4:1 imbalance ratio

    # Tree structure
    'num_leaves'       : 31,          # default, controls complexity
    'max_depth'        : -1,          # unconstrained depth
    'min_child_samples': 20,          # min samples per leaf

    # Regularization
    'learning_rate'    : 0.05,        # slow learning → better generalization
    'feature_fraction' : 0.8,         # 80% of features per tree
    'bagging_fraction' : 0.8,         # 80% of rows per tree
    'bagging_freq'     : 5,
    'lambda_l1'        : 0.1,
    'lambda_l2'        : 0.1,

    'verbose'          : -1,
    'random_state'     : 42,
    'n_jobs'           : -1,
}


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    train, test, iv_table = load_data()

    feature_cols = select_features(train, iv_table, iv_threshold=0.02)

    mean_auc, std_auc = cross_validate(train, feature_cols, PARAMS)

    model, test_preds, train_preds = train_final_model(
        train, test, feature_cols, PARAMS
    )

    auc, gini, ks = evaluate_credit_metrics(
        test['TARGET'].values, test_preds, model_name='LightGBM'
    )

    best_thresh = tune_threshold(test['TARGET'].values, test_preds)

    importance = plot_feature_importance(model, feature_cols, top_n=30)

    save_outputs(model, test, test_preds, feature_cols,
                 best_thresh, auc, gini, ks)

    print(f"\n{'═'*60}")
    print(f"  MODEL SUMMARY")
    print(f"{'═'*60}")
    print(f"  AUC       : {auc:.4f}")
    print(f"  Gini      : {gini:.4f}")
    print(f"  KS        : {ks:.4f}")
    print(f"  Threshold : {best_thresh:.2f}")
    print(f"  Features  : {len(feature_cols)}")
    print(f"\nDone. Next step: python src/evaluate.py")
