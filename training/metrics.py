import numpy as np
from typing import Dict, List
from scipy import stats
from sklearn.metrics import mean_absolute_error, roc_auc_score

def compute_metrics(predictions, targets, threshold=0.5):
    metrics = {}
    
    pearson_r, pearson_p = stats.pearsonr(predictions, targets)
    metrics['pearson_r'] = pearson_r
    metrics['pearson_p'] = pearson_p
    
    spearman_r, _ = stats.spearmanr(predictions, targets)
    metrics['spearman_r'] = spearman_r
    
    mae = mean_absolute_error(targets, predictions)
    metrics['mae'] = mae
    
    pred_binary = (predictions > threshold).astype(int)
    target_binary = (targets > threshold).astype(int)

    if len(np.unique(target_binary)) > 1:
        auroc = roc_auc_score(target_binary, predictions)
        metrics['auroc'] = auroc
    else:
        metrics['auroc'] = np.nan
    
    return metrics


def compute_all_metrics(predictions, targets):
    all_metrics = {}
    
    for condition in predictions.keys():
        all_metrics[condition] = compute_metrics(predictions[condition], targets[condition])
    
    avg_metrics = {}
    metric_names = list(all_metrics[list(all_metrics.keys())[0]].keys())
    
    for metric in metric_names:
        values = [all_metrics[c][metric] for c in all_metrics]
        values = [v for v in values if not np.isnan(v)]
        avg_metrics[metric] = np.mean(values) if values else np.nan
    
    all_metrics['average'] = avg_metrics
    
    return all_metrics