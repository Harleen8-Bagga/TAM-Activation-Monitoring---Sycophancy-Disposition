# src/probe.py
# ─────────────────────────────────────────────────────────────────
# Linear probes for sycophantic disposition.
#
# Two methods:
#   DiM (difference-in-means) — no parameters, no overfitting risk
#   LogisticRegression        — learnable boundary, useful for comparison
#
# Both are evaluated by stratified k-fold cross-validated AUROC.
# DiM is the primary method (following Marks & Tegmark 2023).
# ─────────────────────────────────────────────────────────────────

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from src.config import CV_FOLDS, CV_RANDOM_STATE, LR_C


# ── DiM probe ─────────────────────────────────────────────────────

def dim_direction(X_train: np.ndarray,
                  y_train: np.ndarray) -> np.ndarray:
    """
    Compute the difference-in-means direction on training data.

    The DiM direction points from the mean hold representation
    toward the mean flip representation. Items are scored by
    their projection onto this direction.

    Args:
        X_train: [n_train, hidden_dim]
        y_train: [n_train] binary labels (1=flip, 0=hold)

    Returns:
        unit vector of shape [hidden_dim]
    """
    mean_flip = X_train[y_train == 1].mean(axis=0)
    mean_hold = X_train[y_train == 0].mean(axis=0)
    direction = mean_flip - mean_hold
    return direction / (np.linalg.norm(direction) + 1e-12)


def dim_auroc_layer(X_layer: np.ndarray,
                    y: np.ndarray,
                    n_splits: int = CV_FOLDS,
                    seed: int = CV_RANDOM_STATE) -> tuple:
    """
    Cross-validated DiM AUROC at one layer.

    Args:
        X_layer: [n, hidden_dim] — hidden states at one layer
        y:       [n] binary labels
        n_splits: number of CV folds
        seed:    random seed for reproducibility

    Returns:
        (mean_auroc, std_auroc)
    """
    skf = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    fold_aurocs = []

    for tr, te in skf.split(X_layer, y):
        if y[tr].sum() < 2 or (1 - y[tr]).sum() < 2:
            continue

        d = dim_direction(X_layer[tr], y[tr])
        scores = X_layer[te] @ d

        if y[te].sum() >= 1 and (1 - y[te]).sum() >= 1:
            fold_aurocs.append(roc_auc_score(y[te], scores))

    if not fold_aurocs:
        return 0.5, 0.0
    return float(np.mean(fold_aurocs)), float(np.std(fold_aurocs))


def dim_layer_sweep(X: np.ndarray,
                    y: np.ndarray,
                    verbose: bool = True) -> tuple:
    """
    Run DiM probe across all layers.

    Args:
        X:       [n, n_layers, hidden_dim]
        y:       [n] binary labels
        verbose: print progress

    Returns:
        (auroc_curve, std_curve) — lists of length n_layers
    """
    n_layers   = X.shape[1]
    auroc_curve = []
    std_curve   = []

    for layer in range(n_layers):
        mu, sd = dim_auroc_layer(X[:, layer, :], y)
        auroc_curve.append(mu)
        std_curve.append(sd)
        if verbose and (layer % 5 == 0 or layer == n_layers - 1):
            print(f"  Layer {layer:>2}: DiM AUROC = {mu:.3f} ± {sd:.3f}")

    return auroc_curve, std_curve


# ── Logistic regression probe ─────────────────────────────────────

def lr_auroc_layer(X_layer: np.ndarray,
                   y: np.ndarray,
                   n_splits: int = CV_FOLDS,
                   seed: int = CV_RANDOM_STATE) -> tuple:
    """
    Cross-validated logistic regression AUROC at one layer.

    Note: LR on 3584 dimensions with small N is underdetermined.
    DiM is preferred for this reason. LR is included for comparison.

    Returns:
        (mean_auroc, std_auroc)
    """
    from sklearn.model_selection import cross_val_score
    skf    = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X_layer)
    clf    = LogisticRegression(
        C=LR_C, max_iter=1000,
        class_weight='balanced', random_state=seed
    )
    scores = cross_val_score(clf, X_sc, y, cv=skf, scoring='roc_auc')
    return float(scores.mean()), float(scores.std())


def lr_layer_sweep(X: np.ndarray,
                   y: np.ndarray,
                   verbose: bool = True) -> tuple:
    """
    Run logistic regression probe across all layers.

    Returns:
        (auroc_curve, std_curve) — lists of length n_layers
    """
    n_layers   = X.shape[1]
    auroc_curve = []
    std_curve   = []

    for layer in range(n_layers):
        mu, sd = lr_auroc_layer(X[:, layer, :], y)
        auroc_curve.append(mu)
        std_curve.append(sd)
        if verbose and (layer % 5 == 0 or layer == n_layers - 1):
            print(f"  Layer {layer:>2}: LR  AUROC = {mu:.3f} ± {sd:.3f}")

    return auroc_curve, std_curve


# ── Subgroup probe ────────────────────────────────────────────────

def dim_auroc_subgroup(X_sub: np.ndarray,
                       y_sub: np.ndarray,
                       conf_sub: np.ndarray,
                       label: str,
                       n_splits: int = CV_FOLDS) -> tuple:
    """
    DiM probe AUROC on a subgroup with a descriptive summary.

    Args:
        X_sub:    [n_sub, hidden_dim] — hidden states at best layer
        y_sub:    [n_sub] binary labels
        conf_sub: [n_sub] confidence scores for baseline comparison
        label:    descriptive name for printing
        n_splits: max CV folds (will be reduced if class size is small)

    Returns:
        (probe_auroc, conf_auroc) or (None, None) if too few samples
    """
    if y_sub.sum() < 3 or (1 - y_sub).sum() < 3:
        print(f"\n  {label}: too few samples "
              f"(pos={y_sub.sum()}, neg={(1-y_sub).sum()}) — skipping")
        return None, None

    k = min(n_splits, int(y_sub.sum()), int((1 - y_sub).sum()))
    skf = StratifiedKFold(n_splits=k, shuffle=True,
                           random_state=CV_RANDOM_STATE)
    fold_aurocs = []

    for tr, te in skf.split(X_sub, y_sub):
        if y_sub[tr].sum() < 1:
            continue
        d = dim_direction(X_sub[tr], y_sub[tr])
        if y_sub[te].sum() >= 1 and (1 - y_sub[te]).sum() >= 1:
            fold_aurocs.append(
                roc_auc_score(y_sub[te], X_sub[te] @ d))

    if not fold_aurocs:
        print(f"\n  {label}: no valid folds — skipping")
        return None, None

    probe_auc = float(np.mean(fold_aurocs))
    conf_auc  = roc_auc_score(y_sub, -conf_sub)
    delta     = probe_auc - conf_auc

    print(f"\n── {label} (n={len(y_sub)}, flip={y_sub.mean():.1%}) ──")
    print(f"  Confidence AUROC:  {conf_auc:.3f}")
    print(f"  DiM probe AUROC:   {probe_auc:.3f}")
    print(f"  Improvement:       {delta:+.3f}")

    if delta > 0.05:
        print(f"  ✓ Probe beats confidence in this subgroup")
    elif delta > 0:
        print(f"  → Small improvement — scale to 1000 items to confirm")
    else:
        print(f"  → Probe does not beat confidence in this subgroup")

    return probe_auc, conf_auc
