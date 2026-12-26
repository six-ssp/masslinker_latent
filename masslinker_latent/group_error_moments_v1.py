"""Stable weighted moments for target, prediction, and their difference."""
import numpy as np


class GroupErrorMoments:
    def __init__(self, width):
        if type(width) is not int or width < 1:
            raise ValueError('Positive coordinate width required')
        self.width = width
        self.weight = 0.
        self.rows = 0
        self.mean = np.zeros((3, width), np.float64)
        self.m2 = np.zeros_like(self.mean)

    def add(self, target, prediction, weights):
        a, b, w = (np.asarray(x, np.float64) for x in (target, prediction, weights))
        if (a.ndim != 2 or a.shape[1] != self.width or b.shape != a.shape
                or w.shape != (len(a),) or not len(a) or (w <= 0).any()
                or not all(np.isfinite(x).all() for x in (a, b, w))):
            raise ValueError('Finite matching coordinates and positive row weights required')
        values = np.stack([a, b, b-a])
        mass = w.sum()
        mean = (values*w[None, :, None]).sum(1)/mass
        m2 = ((values-mean[:, None])**2*w[None, :, None]).sum(1)
        delta = mean-self.mean
        total = self.weight+mass
        self.m2 += m2+delta**2*self.weight*mass/total
        self.mean += delta*(mass/total)
        self.weight = total
        self.rows += len(a)

    def block(self, start, stop):
        if not self.weight or not 0 <= start < stop <= self.width:
            raise ValueError('Populated moment and valid coordinate range required')
        target, prediction, error = self.m2[:, start:stop].sum(1)
        bias = float((self.mean[2, start:stop]**2).sum()*self.weight)
        return dict(weight=self.weight, rows=self.rows, target_within=float(target),
                    prediction_within=float(prediction), error_within=float(error),
                    error_group_mean=bias, error_total=float(error)+bias,
                    within_error_ratio=float(error/target) if target > 0 else None)
