"""rocket-r2 — weighted LOG-ODDS fusion of four decorrelated components.

    z    = (w_stack*logit(stack) + w_mono*logit(mono)
            + w_mlp*logit(mlp) + w_drse*logit(drse)) / sum(w)
    r2   = sigmoid(z)

Components (unchanged from the dragon-0 recipe — this is a fine-tune, not a rewrite):
  stack  StackingClassifier(LGBM+XGB+CatBoost+ET+RF -> LR meta) on the phasberg view
  mono   sign-constrained XGBoost vote on the phasberg view (drift-stable)
  mlp    PCA -> MLP vote on the v2+phasberg UNION (a non-tree family; decorrelated)
  drse   drift-robust subspace ensemble on the v2 view (a feature space no other
         component sees)

Why log-odds instead of ranks (r1/r3 take the other side of this bet):
  Rank fusion deliberately discards magnitude — every component gets an equal say in
  the ordering no matter how sure it is. Averaging in logit space is the classic
  product-of-experts fusion: it keeps confidence, so a component that is rarely but
  strongly right can pull a chunk to the top. The reward's 0.25*recall@fpr<=0.05 term
  is settled entirely at the top of the ranking, where ranks saturate (the top few
  chunks all sit at rank ~1.0) but log-odds keep separating.

  The trade is calibration risk: logit fusion trusts the numbers, so a
  systematically over-confident component would drag the blend. That is priced into
  the weights (variant.W_PRIOR) — the under-confident DRSE gets the smallest share —
  and the walk-forward selection re-checks it against real held-out dates every
  retrain.

The sigmoid at the end is monotone in z, so it changes no ordering and therefore no
reward; it exists only to hand back a probability-shaped score in [0, 1].

blend() is the ONE definition of the aggregation. train_rocket.py's walk-forward calls
this exact function to score candidate weights, and RocketEnsemble.score() calls it to
serve. dragon-0 kept two hand-synced copies (D0Ensemble.score and train's blend()); a
drift between them silently invalidates the whole walk-forward, so there is now one.

Picklable. stack/mono take phasberg; mlp takes hstack([v2, phasberg]); drse takes v2.
"""

import numpy as np

from variant import W_PRIOR

PARTS = ("stack", "mono", "mlp", "drse")

# Clip before the log so a component returning a hard 0.0/1.0 cannot produce an
# infinite log-odds and swallow the whole blend.
_EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -60.0, 60.0)))


def blend(parts, weights=None):
    """Weighted mean of per-component log-odds, mapped back through a sigmoid.

    parts: {component name -> P(bot) array}, all the same length.

    Unlike rank fusion this needs no special case for a single chunk: log-odds are
    defined per-sample, so a one-chunk probe fuses exactly the same way a full
    80-chunk validator batch does.
    """
    w = dict(weights or W_PRIOR)
    total = float(sum(w[k] for k in PARTS))
    if total <= 0:
        raise ValueError(f"blend weights must sum > 0, got {w}")

    z = np.zeros(np.asarray(parts[PARTS[0]], dtype=float).size, dtype=float)
    for name in PARTS:
        z += w[name] * _logit(parts[name])
    return _sigmoid(z / total)


class RocketEnsemble:
    """The served rocket-r2 model. Holds its four fitted components + column order."""

    variant = "r2"
    fusion = "weighted-logit"

    def __init__(self, stack, mono, mlp, drse, cols_ph, cols_v2, weights=None):
        self.stack = stack
        self.mono = mono
        self.mlp = mlp
        self.drse = drse
        self.cols_ph = cols_ph
        self.cols_v2 = cols_v2
        self.weights = dict(weights) if weights else dict(W_PRIOR)

    def components(self, Xph, Xv2):
        """Per-component P(bot). Kept separate from blend() so the trainer can fit
        once per walk-forward date and then score every candidate weighting off the
        same predictions."""
        Xph = np.asarray(Xph, dtype=float)
        Xv2 = np.asarray(Xv2, dtype=float)
        Xun = np.hstack([Xv2, Xph])
        return {
            "stack": self.stack.predict_proba(Xph)[:, 1],
            "mono": self.mono.predict_proba(Xph)[:, 1],
            "mlp": self.mlp.predict_proba(Xun)[:, 1],
            "drse": self.drse.predict_proba(Xv2)[:, 1],
        }

    def score(self, Xph, Xv2):
        """Xph: phasberg matrix in cols_ph order; Xv2: v2 matrix in cols_v2 order."""
        return blend(self.components(Xph, Xv2), self.weights)
