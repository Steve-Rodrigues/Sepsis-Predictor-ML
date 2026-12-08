import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)


# ---------------------------------------------------------------- thresholds

#the threshold that gives at least the target recall with the best precision left
def thresh_for_recall(prec, rec, thresh, target):
    ok = rec[:-1] >= target #prec/rec have one more element than thresh, so drop the last one to line up
    p, r, t = prec[:-1][ok], rec[:-1][ok], thresh[ok]
    i = np.argmax(p)
    return t[i], p[i], r[i]


# ---------------------------------------------------------------- early alarm metrics

#df with patient ids, labels, hour in the ICU, predicted probabilities, onset hour and alarm (1 if proba >= threshold)
def create_alarm_df(groups, X, y, probas, threshold):
    df = pd.DataFrame({'patient_id': np.asarray(groups), 'SepsisLabel': np.asarray(y),
                       'ICULOS': np.asarray(X['ICULOS']), 'predicted_proba': np.asarray(probas)})
    septic_hours = df['ICULOS'].where(df['SepsisLabel'] == 1)
    df['onset'] = septic_hours.groupby(df['patient_id']).transform('min') + 6 #real onset is 6 hours after the first label
    df['alarm'] = (df['predicted_proba'] >= threshold).astype(int)
    return df


#per patient alarm metrics:
#  early_alarm_percentage: septic patients with an alarm 1-12 hours before onset
#  timely_alarm_percentage: septic patients with an alarm 12 hours before to 3 hours after onset (the physionet challenge window)
#  fpr: non septic patients who got at least one false alarm
#  all_before_onset: septic patients with any alarm before onset
#  median_hours_early: median of each patient's earliest alarm inside the timely window
def early_alarm_metrics(df):
    df = df.copy()
    df['hours_from_onset'] = (df['onset'] - df['ICULOS']).where(df['alarm'] == 1) #positive = before onset

    septic_patients = df.loc[df['onset'].notna(), 'patient_id'].nunique()
    non_septic = df.loc[df['onset'].isna(), 'patient_id'].nunique()

    early_patients = df.loc[df['hours_from_onset'].between(1, 12), 'patient_id'].nunique()
    timely_patients = df.loc[df['hours_from_onset'].between(-3, 12), 'patient_id'].nunique()
    false_positives = df.loc[(df['onset'].isna()) & (df['alarm'] == 1), 'patient_id'].nunique()
    all_early_patients = df.loc[df['hours_from_onset'] > 0, 'patient_id'].nunique()

    timely_window = df[df['hours_from_onset'].between(-3, 12)]
    earliest_in_window = timely_window.groupby('patient_id')['hours_from_onset'].max()

    return {'early_alarm_percentage': round(early_patients / septic_patients, 2),
            'timely_alarm_percentage': round(timely_patients / septic_patients, 2),
            'fpr': round(false_positives / non_septic, 2),
            'all_before_onset': round(all_early_patients / septic_patients, 2),
            'median_hours_early': earliest_in_window.median()}


#runs the early alarm metrics at the threshold for each target recall and returns one row per target
def threshold_sweep(y, probas, groups, X, targets=(0.5, 0.6, 0.7, 0.8, 0.9)):
    prec, rec, thresh = precision_recall_curve(y, probas)
    rows = []
    for target in targets:
        t, p, r = thresh_for_recall(prec, rec, thresh, target)
        metrics = early_alarm_metrics(create_alarm_df(groups, X, y, probas, t))
        rows.append({'target_recall': target, 'threshold': t, 'row_precision': p, 'row_recall': r, **metrics})
    return pd.DataFrame(rows).set_index('target_recall')


# ---------------------------------------------------------------- scores / plots

#roc auc and average precision for a set of predicted probabilities
def score_summary(y, probas):
    return {'roc_auc': roc_auc_score(y, probas), 'avg_precision': average_precision_score(y, probas)}


#roc curve with the best balance of catching sepsis vs false alarms marked (Youden's J = tpr - fpr)
def plot_roc(y, probas, model_name='Model'):
    fpr, tpr, thresholds = roc_curve(y, probas)
    auc_score = roc_auc_score(y, probas)
    best_idx = np.argmax(tpr - fpr)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc_score:.3f})')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random guess (AUC = 0.5)')
    plt.scatter(fpr[best_idx], tpr[best_idx], color='red', zorder=5,
                label=f'Best threshold = {thresholds[best_idx]:.3f}')
    plt.xlabel('False Positive Rate (non-sepsis flagged as sepsis)')
    plt.ylabel('True Positive Rate (sepsis caught)')
    plt.title(f'ROC Curve - {model_name}')
    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.show()


#precision-recall curve next to precision & recall vs threshold
def plot_precision_recall(y, probas, model_name='Model'):
    prec, rec, thresh = precision_recall_curve(y, probas)
    ap = average_precision_score(y, probas)
    baseline = np.mean(y) #share of positives, a random model scores this

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(rec, prec, lw=2, label=f"{model_name} (AP = {ap:.3f})")
    axes[0].axhline(baseline, color="gray", ls="--", label=f"No-skill baseline ({baseline:.3f})")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-Recall Curve")

    axes[1].plot(thresh, prec[:-1], lw=2, label="Precision")
    axes[1].plot(thresh, rec[:-1], lw=2, label="Recall")
    axes[1].set_xlabel("Decision threshold")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Precision & Recall vs Threshold")

    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
