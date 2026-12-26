"""Training-only PCA via a sample Gram matrix for very wide RBF features.

This is a linear-compression diagnostic, separate from the pathway encoder.
No labels enter fitting. A dual representation avoids saving a large dense
feature-by-component matrix for every nested-CV fold.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler


class LinearBottleneck:
    def __init__(self, max_components=256):
        if not isinstance(max_components, int) or max_components < 1:
            raise ValueError('Positive integer component count required')
        self.max_components = max_components

    def fit(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or len(x) < 2 or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError('Finite 2D training features with at least two rows required')
        self.scaler_ = StandardScaler().fit(x)
        z = self.scaler_.transform(x)
        self.pca_mean_ = z.mean(axis=0)
        z -= self.pca_mean_
        gram = z @ z.T
        eigenvalues, vectors = np.linalg.eigh(gram)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues, vectors = eigenvalues[order], vectors[:, order]
        threshold = max(0., eigenvalues[0]) * max(z.shape) * np.finfo(np.float64).eps
        keep = min(self.max_components, len(x)-1, x.shape[1], int((eigenvalues > threshold).sum()))
        if keep < 1:
            raise ValueError('Training matrix has no nonconstant signal')
        self.singular_values_ = np.sqrt(eigenvalues[:keep])
        self.dual_ = vectors[:, :keep] / self.singular_values_[None, :]
        self.reference_ = z
        self.training_scores_ = gram @ self.dual_
        self.n_components_ = keep
        return self

    def transform(self, x):
        if not hasattr(self, 'dual_'):
            raise ValueError('Fit training features before transform')
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.reference_.shape[1] or not np.isfinite(x).all():
            raise ValueError('Finite held-out features with matching width required')
        z = self.scaler_.transform(x) - self.pca_mean_
        return (z @ self.reference_.T) @ self.dual_

    def state(self):
        """Small artifact; reconstruct references from pinned training features."""
        return dict(mean=self.scaler_.mean_, scale=self.scaler_.scale_,
                    pca_mean=self.pca_mean_, dual=self.dual_,
                    singular_values=self.singular_values_)
