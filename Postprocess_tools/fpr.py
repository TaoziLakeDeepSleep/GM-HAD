import numpy as np
from sklearn.metrics import roc_curve

def fpr_at_tpr_interpolated(y_true, y_score, target_tpr=0.95):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    val = np.interp(target_tpr, tpr, fpr)
    return val