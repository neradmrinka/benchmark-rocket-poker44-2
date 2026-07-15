"""rocket-r2 "logit" — this miner's identity and tuned hyper-parameters.

Everything that separates this miner from its siblings (r1 rank-fusion, r3
consensus-fusion, r4 trimmed-fusion) lives in this file and in rocket_ensemble.py.
The feature views, the data loader and the promotion guards are shared — the
*model* is not.

r2 in one line: the dragon-0 four components, fused in LOG-ODDS space instead of
rank space, with the blend weights fitted by walk-forward.

Why fuse logits rather than ranks:
  Rank fusion (r1's bet, and d0's) throws away magnitude on purpose — it only asks
  each component for an ordering. That is robust, but it also means a component
  that is *certain* a chunk is a bot counts exactly as much as one that mildly
  prefers it. Averaging log-odds keeps that confidence, so a component that is
  rarely-but-strongly right can carry a chunk over the line. The reward's
  0.25*recall@fpr<=0.05 term is decided entirely at the very top of the ranking,
  which is precisely where confidence separates and rank saturates.

  The cost is real and worth stating: logit fusion is only as good as the
  components' calibration. The stack's LR meta-learner and the soft-voting XGB are
  reasonably calibrated; the subspace-averaged DRSE is systematically
  under-confident, which is why it carries the lowest weight of the four here
  (0.20) rather than r1's 0.26. This is the deliberate opposite bet to r1 — if
  calibration holds, r2 wins the top of the ranking; if it does not, r1 is safer.

This prior is a hypothesis, not a result. train_rocket.py walk-forward-scores every
candidate in W_GRID on held-out dates and only moves off the prior when the data
pays for it by more than W_SELECT_MARGIN.
"""

# --- published identity (mirrored into the manifest) ------------------------ #
SLUG = "r2"
FAMILY = "logit-fusion"
VERSION = "4.2"
FRAMEWORK = "sklearn-stack+monotone-xgb+pca-mlp+drse/weighted-logit-fusion"
SUMMARY = (
    "Weighted log-odds fusion of four decorrelated components over three feature "
    "views (phasberg / union / v2). Blend weights selected by walk-forward."
)

# --- blend weights --------------------------------------------------------- #
# Prior = where this variant believes the optimum sits. W_GRID[0] MUST be the prior
# (train_rocket.py falls back to it when nothing beats it convincingly).
W_PRIOR = {"stack": 0.30, "mono": 0.22, "mlp": 0.28, "drse": 0.20}
W_GRID = [
    W_PRIOR,
    {"stack": 0.30, "mono": 0.20, "mlp": 0.30, "drse": 0.20},  # d0's published point
    {"stack": 0.34, "mono": 0.24, "mlp": 0.26, "drse": 0.16},
    {"stack": 0.28, "mono": 0.18, "mlp": 0.32, "drse": 0.22},
    {"stack": 0.32, "mono": 0.26, "mlp": 0.24, "drse": 0.18},
    {"stack": 0.26, "mono": 0.22, "mlp": 0.30, "drse": 0.22},
    {"stack": 0.36, "mono": 0.20, "mlp": 0.28, "drse": 0.16},
]
# Reward gain required before abandoning the prior. The walk-forward pool is only a
# few dates deep, so a hair's-breadth win is noise, not evidence.
W_SELECT_MARGIN = 0.002

# --- component hyper-parameters -------------------------------------------- #
# Tuned for calibration rather than raw separation, because logit fusion reads the
# magnitudes: a deeper/wider stack with a stronger-regularised meta-learner (meta_c
# 0.5 vs r1's 1.0) and cv=5 gives the LR meta more honest out-of-fold material to
# calibrate on.
SEED = 2

STACK = dict(
    lgb_n=650, lgb_lr=0.025, lgb_leaves=95,
    xgb_n=550, xgb_lr=0.04, xgb_depth=5,
    cat_n=650, cat_lr=0.035, cat_depth=7,
    et_n=600, et_depth=16,
    rf_n=500, rf_depth=16,
    meta_c=0.5, cv=5,
)
MONO = dict(k=3, n=500, lr=0.03, depth=5, min_child_weight=3,
            subsample=0.85, colsample=0.75, reg_lambda=2.0, gamma=0.3)
MLP = dict(k=3, pca=60, hidden=(96,), alpha=1.0, max_iter=800)
DRSE = dict(n=10, ff=0.75, seed=22)

# --- monotone-constraint mining -------------------------------------------- #
# Looser than r1's: a constrained model is a *calibrated* model's friend (monotone
# XGB extrapolates sanely off-distribution), so r2 accepts slightly weaker evidence
# per column to constrain more of them.
MONO_MIN_DATES = 4
MONO_MIN_AGREE = 0.70
MONO_MIN_RHO = 0.04
