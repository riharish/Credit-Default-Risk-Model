"""
evaluate.py
Full model evaluation for credit risk.

Flow:
  1. Load model + predictions + data
  2. Regularization tuning — fix overfit gap
  3. ROC curve plot
  4. KS plot — the separation curve banks use
  5. SHAP values — global feature importance + individual explanations
  6. Adverse action reasons — top negative SHAP per rejected applicant
  7. PSI — population stability index
  8. Business threshold selection
  9. Save evaluation report

Run: python src/evaluate.py
Outputs: outputs/evaluate/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import lightgbm as lgb
import shap
import os, sys

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics         import roc_auc_score, roc_curve

sys.path.append(os.path.dirname(__file__))

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
MODEL_DIR  = os.path.join(OUTPUT_DIR, 'model')
EVAL_DIR   = os.path.join(OUTPUT_DIR, 'evaluate')
os.makedirs(EVAL_DIR, exist_ok=True)


def print_section(title):
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")


def compute_ks(y_true, y_pred):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    ks_idx       = np.argmax(tpr - fpr)
    ks           = (tpr - fpr)[ks_idx]
    ks_threshold = thresholds[ks_idx]
    return ks, ks_threshold, fpr, tpr, thresholds


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD
# ══════════════════════════════════════════════════════════════════════════════

def load_all():
    print_section("STEP 1 — LOAD MODEL + DATA")

    model    = lgb.Booster(model_file=os.path.join(MODEL_DIR, 'lgbm_model.txt'))
    train    = pd.read_csv(os.path.join(OUTPUT_DIR, 'train.csv'))
    test     = pd.read_csv(os.path.join(OUTPUT_DIR, 'test.csv'))
    iv_table = pd.read_csv(os.path.join(OUTPUT_DIR, 'iv_table.csv'))
    preds_df = pd.read_csv(os.path.join(MODEL_DIR,  'predictions.csv'))

    all_features = [c for c in train.columns if c not in ['SK_ID_CURR', 'TARGET']]
    iv_pass      = set(iv_table[iv_table['iv'] >= 0.02]['feature'].tolist())
    binary_flags = [c for c in all_features if c.startswith('FLAG_') or
                    c in ['CODE_GENDER','NAME_CONTRACT_TYPE','FLAG_OWN_CAR',
                           'FLAG_OWN_REALTY','DAYS_EMPLOYED_ANOMALY',
                           'OCCUPATION_UNKNOWN','REG_CITY_NOT_LIVE_CITY',
                           'REG_CITY_NOT_WORK_CITY','LIVE_CITY_NOT_WORK_CITY']]
    feature_cols = sorted(list(iv_pass | set(binary_flags)))

    print(f"  Model loaded   : {model.num_trees()} trees")
    print(f"  Train          : {train.shape}")
    print(f"  Test           : {test.shape}")
    print(f"  Features       : {len(feature_cols)}")
    return model, train, test, preds_df, feature_cols


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — REGULARIZATION TUNING
# ══════════════════════════════════════════════════════════════════════════════

def tune_regularization(train, feature_cols):
    print_section("STEP 2 — REGULARIZATION TUNING")
    print("  Goal: reduce train/test AUC gap from 0.057")
    print("  Testing 3 param sets via 5-fold CV...\n")

    base = {
        'objective'        : 'binary',
        'metric'           : 'auc',
        'boosting_type'    : 'gbdt',
        'scale_pos_weight' : 11.39,
        'learning_rate'    : 0.05,
        'verbose'          : -1,
        'random_state'     : 42,
        'n_jobs'           : -1,
    }

    param_sets = [
        {
            'label'            : 'Original',
            'num_leaves'       : 31,
            'min_child_samples': 20,
            'feature_fraction' : 0.8,
            'bagging_fraction' : 0.8,
            'bagging_freq'     : 5,
            'lambda_l1'        : 0.1,
            'lambda_l2'        : 0.1,
        },
        {
            'label'            : 'Tighter leaves',
            'num_leaves'       : 20,
            'min_child_samples': 50,
            'feature_fraction' : 0.8,
            'bagging_fraction' : 0.8,
            'bagging_freq'     : 5,
            'lambda_l1'        : 0.1,
            'lambda_l2'        : 0.1,
        },
        {
            'label'            : 'Strong regularization',
            'num_leaves'       : 20,
            'min_child_samples': 100,
            'feature_fraction' : 0.7,
            'bagging_fraction' : 0.7,
            'bagging_freq'     : 5,
            'lambda_l1'        : 0.5,
            'lambda_l2'        : 0.5,
        },
    ]

    X   = train[feature_cols].values
    y   = train['TARGET'].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results      = []
    best_params  = None
    best_auc     = 0

    for ps in param_sets:
        label  = ps.pop('label')
        params = {**base, **ps}
        aucs   = []

        for tr_idx, val_idx in skf.split(X, y):
            dtrain = lgb.Dataset(X[tr_idx], label=y[tr_idx])
            dval   = lgb.Dataset(X[val_idx], label=y[val_idx], reference=dtrain)
            m = lgb.train(
                params, dtrain,
                num_boost_round=1000,
                valid_sets=[dval],
                callbacks=[
                    lgb.early_stopping(50, verbose=False),
                    lgb.log_evaluation(-1)
                ]
            )
            aucs.append(roc_auc_score(y[val_idx], m.predict(X[val_idx])))

        mean_auc = np.mean(aucs)
        std_auc  = np.std(aucs)
        print(f"  {label:<25}  CV AUC: {mean_auc:.4f} ± {std_auc:.4f}")

        if mean_auc > best_auc:
            best_auc    = mean_auc
            best_params = params

        ps['label'] = label  # restore

    print(f"\n  Best CV AUC: {best_auc:.4f}")
    return best_params


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — ROC CURVE
# ══════════════════════════════════════════════════════════════════════════════

def plot_roc(y_true, y_pred):
    print_section("STEP 3 — ROC CURVE")

    fpr, tpr, _ = roc_curve(y_true, y_pred)
    auc         = roc_auc_score(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color='steelblue', lw=2, label=f'LightGBM (AUC = {auc:.4f})')
    ax.plot([0,1],[0,1], 'k--', lw=1, label='Random (AUC = 0.50)')
    ax.fill_between(fpr, tpr, alpha=0.08, color='steelblue')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve — Credit Default Prediction', fontsize=13)
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'roc_curve.png'), dpi=150)
    plt.close()
    print(f"  AUC: {auc:.4f}")
    print(f"  → Saved: outputs/evaluate/roc_curve.png")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — KS PLOT
# ══════════════════════════════════════════════════════════════════════════════

def plot_ks(y_true, y_pred):
    print_section("STEP 4 — KS PLOT")

    ks, ks_t, fpr, tpr, thresholds = compute_ks(y_true, y_pred)

    scores_good = y_pred[y_true == 0]
    scores_bad  = y_pred[y_true == 1]
    sorted_all  = np.sort(y_pred)
    cdf_good    = np.array([(scores_good <= t).mean() for t in sorted_all])
    cdf_bad     = np.array([(scores_bad  <= t).mean() for t in sorted_all])
    ks_idx      = np.argmax(np.abs(cdf_good - cdf_bad))
    ks_x        = sorted_all[ks_idx]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(sorted_all, cdf_good, color='steelblue', lw=2, label='Good (Repaid)')
    axes[0].plot(sorted_all, cdf_bad,  color='tomato',    lw=2, label='Bad (Default)')
    axes[0].axvline(ks_x, color='gray', linestyle='--', lw=1.5,
                    label=f'KS={ks:.4f} @ {ks_x:.3f}')
    axes[0].set_xlabel('Predicted PD Score')
    axes[0].set_ylabel('Cumulative Distribution')
    axes[0].set_title('KS Plot — Good vs Bad Separation', fontsize=12)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].hist(scores_good, bins=50, alpha=0.6, color='steelblue',
                 density=True, label=f'Good (n={len(scores_good):,})')
    axes[1].hist(scores_bad,  bins=50, alpha=0.6, color='tomato',
                 density=True, label=f'Bad  (n={len(scores_bad):,})')
    axes[1].set_xlabel('Predicted PD Score')
    axes[1].set_ylabel('Density')
    axes[1].set_title('Score Distribution — Good vs Bad', fontsize=12)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle(f'KS Statistic: {ks:.4f}  |  Threshold: {ks_t:.4f}', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'ks_plot.png'), dpi=150, bbox_inches='tight')
    plt.close()

    if   ks < 0.20: level = 'Poor'
    elif ks < 0.30: level = 'Fair'
    elif ks < 0.40: level = 'Good'
    elif ks < 0.50: level = 'Very good'
    else:           level = 'Excellent'

    print(f"  KS Statistic : {ks:.4f}  → {level}")
    print(f"  KS Threshold : {ks_t:.4f}")
    print(f"  → Saved: outputs/evaluate/ks_plot.png")
    return ks


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — SHAP VALUES
# ══════════════════════════════════════════════════════════════════════════════

def compute_shap(model, test, feature_cols, n_samples=2000):
    print_section("STEP 5 — SHAP VALUES")
    print(f"  Computing SHAP on {n_samples} test samples...")

    sample      = test[feature_cols].sample(n=n_samples, random_state=42)
    explainer   = shap.TreeExplainer(model)
    raw         = explainer.shap_values(sample.values)

    # New SHAP versions return a list [neg_class, pos_class] for binary
    # We want the positive class (default=1) SHAP values
    shap_values = raw[1] if isinstance(raw, list) else raw

    # Summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, sample, feature_names=feature_cols,
                      show=False, max_display=20)
    plt.title('SHAP Summary — Global Feature Impact', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'shap_summary.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved: outputs/evaluate/shap_summary.png")

    # Mean |SHAP| bar
    mean_shap = pd.DataFrame({
        'feature'  : feature_cols,
        'mean_shap': np.abs(shap_values).mean(axis=0)
    }).sort_values('mean_shap', ascending=False)

    print(f"\n  Top 15 by mean |SHAP|:")
    print(f"  {'Rank':<5} {'Feature':<40} {'Mean |SHAP|':>12}")
    print(f"  {'─'*58}")
    for rank, (_, row) in enumerate(mean_shap.head(15).iterrows(), 1):
        print(f"  {rank:<5} {row['feature']:<40} {row['mean_shap']:>12.5f}")

    top = mean_shap.head(20).sort_values('mean_shap')
    plt.figure(figsize=(9, 7))
    plt.barh(top['feature'], top['mean_shap'], color='steelblue', edgecolor='white')
    plt.title('Mean |SHAP| — Top 20 Features', fontsize=13)
    plt.xlabel('Mean |SHAP| (average impact on prediction)')
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'shap_bar.png'), dpi=150)
    plt.close()
    print(f"  → Saved: outputs/evaluate/shap_bar.png")

    return shap_values, sample, explainer


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — ADVERSE ACTION REASONS
# For each rejected applicant: top negative SHAP = reasons for decline
# This is what ECOA requires lenders to tell declined applicants
# ══════════════════════════════════════════════════════════════════════════════

def adverse_action_reasons(model, test, feature_cols, preds_df, n_examples=3):
    print_section("STEP 6 — ADVERSE ACTION REASONS")
    print("  ECOA requires lenders to tell declined applicants WHY.")
    print("  Top negative SHAP contributors = adverse action reasons.\n")

    rejected   = preds_df[preds_df['PREDICTED'] == 1].head(n_examples)
    explainer  = shap.TreeExplainer(model)

    for i, (_, row) in enumerate(rejected.iterrows(), 1):
        sk_id    = row['SK_ID_CURR']
        pd_score = row['PD_SCORE']
        actual   = row['TARGET']

        app_data = test[test['SK_ID_CURR'] == sk_id][feature_cols]
        if app_data.empty:
            continue

        # Handle new SHAP list output — take positive class (default=1)
        raw = explainer.shap_values(app_data.values)
        sv  = raw[1][0] if isinstance(raw, list) else raw[0]

        df = pd.DataFrame({'feature': feature_cols, 'shap': sv})

        # Positive SHAP = pushes prediction toward default (bad) = risk factor
        # Negative SHAP = pushes prediction away from default = mitigating factor
        risk_factors = df.nlargest(3, 'shap')    # most positive = drives default
        mitigating   = df.nsmallest(3, 'shap')   # most negative = reduces default risk

        print(f"  ── Applicant {i}  (SK_ID: {sk_id}) ──────────────────")
        print(f"     PD Score : {pd_score:.4f}  |  Actual: {'Bad ← model correct' if actual==1 else 'Good ← false positive'}")

        print(f"\n     Risk factors (pushing toward default — adverse action reasons):")
        for _, r in risk_factors.iterrows():
            val = app_data[r['feature']].values[0]
            print(f"       {r['feature']:<38}  SHAP +{r['shap']:>7.4f}  val {val:.4f}")

        print(f"\n     Mitigating factors (working in applicant's favour):")
        for _, r in mitigating.iterrows():
            val = app_data[r['feature']].values[0]
            print(f"       {r['feature']:<38}  SHAP {r['shap']:>8.4f}  val {val:.4f}")
        print()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — PSI
# PSI < 0.10  → stable
# PSI 0.10–0.25 → slight drift, monitor
# PSI > 0.25  → significant drift, retrain
# ══════════════════════════════════════════════════════════════════════════════

def compute_psi(train_preds, test_preds, n_bins=10):
    print_section("STEP 7 — POPULATION STABILITY INDEX (PSI)")

    bins     = np.linspace(0, 1, n_bins + 1)
    epsilon  = 1e-6

    tr_cnt, _ = np.histogram(train_preds, bins=bins)
    te_cnt, _ = np.histogram(test_preds,  bins=bins)

    tr_pct = np.where(tr_cnt/len(train_preds) == 0, epsilon, tr_cnt/len(train_preds))
    te_pct = np.where(te_cnt/len(test_preds)  == 0, epsilon, te_cnt/len(test_preds))

    psi_bins = (te_pct - tr_pct) * np.log(te_pct / tr_pct)
    psi      = psi_bins.sum()

    print(f"\n  {'Bin':<18} {'Train%':>8}  {'Test%':>8}  {'PSI':>8}")
    print(f"  {'─'*48}")
    for i in range(n_bins):
        label = f"{bins[i]:.1f}–{bins[i+1]:.1f}"
        print(f"  {label:<18} {tr_pct[i]*100:>7.2f}%  "
              f"{te_pct[i]*100:>7.2f}%  {psi_bins[i]:>8.4f}")

    if   psi < 0.10: status = 'Stable'
    elif psi < 0.25: status = 'Slight drift — monitor'
    else:            status = 'Significant drift — consider retraining'
    print(f"\n  Total PSI: {psi:.4f}  →  {status}")

    bin_labels = [f"{bins[i]:.1f}-{bins[i+1]:.1f}" for i in range(n_bins)]
    fig, ax    = plt.subplots(figsize=(10, 5))
    x          = np.arange(n_bins)
    ax.bar(x-0.2, tr_pct*100, 0.4, label='Train', color='steelblue', alpha=0.8)
    ax.bar(x+0.2, te_pct*100, 0.4, label='Test',  color='tomato',    alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, rotation=45, ha='right')
    ax.set_xlabel('Score Bin')
    ax.set_ylabel('% of Population')
    ax.set_title(f'PSI — Train vs Test Score Distribution  (PSI={psi:.4f})', fontsize=12)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, 'psi_plot.png'), dpi=150)
    plt.close()
    print(f"  → Saved: outputs/evaluate/psi_plot.png")
    return psi


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 — BUSINESS THRESHOLD
# Credit risk approach: pick cutoff that achieves target bad rate
# Not F1 — F1 has no meaning in a credit context
# ══════════════════════════════════════════════════════════════════════════════

def business_threshold(y_true, y_pred):
    print_section("STEP 8 — BUSINESS THRESHOLD SELECTION")
    print("  Approach: find cutoff that hits a target bad rate in approved book.")
    print("  Search constrained to 0.05–0.60 — range where model is selective.")
    print("  Overall dataset bad rate is 8.07% — approving everyone trivially")
    print("  hits any target above 8%, so we only search meaningful cutoffs.\n")

    total_bad = y_true.sum()
    records   = []

    # Constrain to 0.05–0.60 — model is only selective in this range
    # Below 0.05: approves almost nobody (too tight)
    # Above 0.60: approves almost everybody (model stops being selective)
    for t in np.arange(0.05, 0.61, 0.001):
        approved = y_pred <= t
        n_app    = approved.sum()
        if n_app == 0: continue
        bad_app  = y_true[approved].sum()
        records.append({
            'threshold'   : round(t, 3),
            'approve_pct' : n_app / len(y_true) * 100,
            'bad_rate'    : bad_app / n_app * 100,
            'caught_bads' : (1 - bad_app / total_bad) * 100,
        })

    df = pd.DataFrame(records)

    # For each target bad rate: find the highest threshold where bad rate
    # stays BELOW the target — most approvals while meeting the constraint
    target_bad_rates = [2, 3, 4, 5, 6]

    print(f"  {'Target Bad%':>12}  {'Threshold':>10}  {'Approve%':>10}  "
          f"{'Actual Bad%':>12}  {'Caught Bads%':>14}")
    print(f"  {'─'*65}")

    recommended = None
    for tbr in target_bad_rates:
        # Filter to rows where bad rate is at or below target
        eligible = df[df['bad_rate'] <= tbr]
        if eligible.empty:
            print(f"  {tbr:>11.0f}%  {'—':>10}  {'no threshold achieves this':>10}")
            continue

        # Take the highest threshold (most approvals) that still meets target
        row = eligible.iloc[-1]
        print(f"  {tbr:>11.0f}%  {row['threshold']:>10.3f}  "
              f"{row['approve_pct']:>9.1f}%  {row['bad_rate']:>11.2f}%  "
              f"{row['caught_bads']:>13.1f}%")

        if tbr == 4:
            recommended = row

    print(f"\n  Full tradeoff curve:")
    print(f"  {'Cutoff':>8}  {'Approve%':>10}  {'Bad Rate':>10}  {'Caught Bads%':>14}")
    print(f"  {'─'*48}")
    for cutoff in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        subset = df[df['threshold'] == round(cutoff, 3)]
        if subset.empty:
            continue
        r = subset.iloc[0]
        print(f"  {cutoff:>8.2f}  {r['approve_pct']:>9.1f}%  "
              f"{r['bad_rate']:>9.2f}%  {r['caught_bads']:>13.1f}%")

    print(f"\n  Recommended operating point: 4% target bad rate")
    if recommended is not None:
        print(f"    Threshold : {recommended['threshold']:.3f}")
        print(f"    Approve%  : {recommended['approve_pct']:.1f}%")
        print(f"    Bad Rate  : {recommended['bad_rate']:.2f}%")
        print(f"    Caught%   : {recommended['caught_bads']:.1f}% of all defaults rejected")
        print(f"\n  Why 4%?")
        print(f"    Overall bad rate is 8.07%. A 4% bad rate in approved book")
        print(f"    means the model is filtering out half the expected defaults —")
        print(f"    a meaningful improvement over approving everyone blindly.")

    return recommended


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 — SAVE REPORT
# ══════════════════════════════════════════════════════════════════════════════

def save_report(auc, gini, ks, psi, rec):
    path = os.path.join(EVAL_DIR, 'evaluation_report.txt')
    with open(path, 'w') as f:
        f.write("Credit Risk Model — Evaluation Report\n")
        f.write("="*45 + "\n\n")
        f.write("PERFORMANCE\n")
        f.write(f"  AUC-ROC          : {auc:.4f}\n")
        f.write(f"  Gini Coefficient : {gini:.4f}\n")
        f.write(f"  KS Statistic     : {ks:.4f}\n\n")
        f.write("STABILITY\n")
        f.write(f"  PSI              : {psi:.4f}\n")
        f.write(f"  Status           : {'Stable' if psi<0.10 else 'Monitor' if psi<0.25 else 'Retrain'}\n\n")
        if rec is not None:
            f.write("RECOMMENDED OPERATING POINT (10% target bad rate)\n")
            f.write(f"  Threshold  : {rec['threshold']:.3f}\n")
            f.write(f"  Approve%   : {rec['approve_pct']:.1f}%\n")
            f.write(f"  Bad Rate   : {rec['bad_rate']:.2f}%\n")
            f.write(f"  Caught%    : {rec['caught_bads']:.1f}%\n\n")
        f.write("OUTPUTS\n")
        for fname in ['roc_curve.png','ks_plot.png','shap_summary.png',
                      'shap_bar.png','psi_plot.png']:
            f.write(f"  outputs/evaluate/{fname}\n")
    print(f"  → Saved: outputs/evaluate/evaluation_report.txt")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    model, train, test, preds_df, feature_cols = load_all()

    train_preds = model.predict(train[feature_cols].values)
    test_preds  = model.predict(test[feature_cols].values)
    y_test      = test['TARGET'].values

    tune_regularization(train, feature_cols)

    plot_roc(y_test, test_preds)
    ks  = plot_ks(y_test, test_preds)

    shap_values, shap_sample, _ = compute_shap(model, test, feature_cols, n_samples=2000)

    adverse_action_reasons(model, test, feature_cols, preds_df, n_examples=3)

    psi = compute_psi(train_preds, test_preds)

    rec = business_threshold(y_test, test_preds)

    auc  = roc_auc_score(y_test, test_preds)
    gini = 2 * auc - 1

    print_section("STEP 9 — SAVING REPORT")
    save_report(auc, gini, ks, psi, rec)

    print(f"\n{'═'*60}")
    print(f"  EVALUATION COMPLETE")
    print(f"{'═'*60}")
    print(f"  AUC   : {auc:.4f}")
    print(f"  Gini  : {gini:.4f}")
    print(f"  KS    : {ks:.4f}")
    print(f"  PSI   : {psi:.4f}")
    print(f"\n  All outputs → outputs/evaluate/")