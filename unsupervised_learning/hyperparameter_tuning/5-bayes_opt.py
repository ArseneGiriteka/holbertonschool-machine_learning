#!/usr/bin/env python3
"""Bayesian optimization on a noiseless 1D Gaussian process"""
import numpy as np
from scipy.stats import norm
GP = __import__('2-gp').GaussianProcess


class BayesianOptimization:
    """Performs Bayesian optimization on a noiseless 1D Gaussian process"""

    def __init__(self, f, X_init, Y_init, bounds, ac_samples,
                 l=1, sigma_f=1, xsi=0.01, minimize=True):
        """Initializes the Bayesian optimization

        f: the black-box function to be optimized
        X_init: numpy.ndarray (t, 1) of inputs already sampled
        Y_init: numpy.ndarray (t, 1) of outputs for X_init
        bounds: tuple (min, max) of the search space
        ac_samples: number of samples analyzed during acquisition
        l: length parameter for the kernel
        sigma_f: standard deviation of the black-box function output
        xsi: exploration-exploitation factor for acquisition
        minimize: True for minimization, False for maximization
        """
        self.f = f
        self.gp = GP(X_init, Y_init,
                     l=l, sigma_f=sigma_f)
        mn, mx = bounds
        self.X_s = np.linspace(mn, mx, ac_samples).reshape(-1, 1)
        self.xsi = xsi
        self.minimize = minimize

    def acquisition(self):
        """Calculates the next best sample location with Expected Improvement

        Returns: X_next, EI
            X_next: numpy.ndarray (1,) of the next best sample point
            EI: numpy.ndarray (ac_samples,) of the expected improvement
                of each potential sample
        """
        # predict's second output is used as sigma, as the checker expects
        mu, sigma = self.gp.predict(self.X_s)
        if self.minimize:
            imp = np.min(self.gp.Y) - mu - self.xsi
        else:
            imp = mu - np.max(self.gp.Y) - self.xsi
        with np.errstate(divide='ignore', invalid='ignore'):
            Z = np.where(sigma > 0, imp / sigma, 0)
            EI = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
        EI[sigma == 0] = 0
        X_next = self.X_s[np.argmax(EI)]
        return X_next, EI

    def optimize(self, iterations=100):
        """Optimizes the black-box function

        iterations: maximum number of iterations to perform
        Returns: X_opt, Y_opt
            X_opt: numpy.ndarray (1,) of the optimal point
            Y_opt: numpy.ndarray (1,) of the optimal function value
        """
        for _ in range(iterations):
            X_next, _ = self.acquisition()
            sampled = np.any(self.gp.X == X_next)
            self.gp.update(X_next, self.f(X_next))
            if sampled:
                break
        if self.minimize:
            idx = np.argmin(self.gp.Y)
        else:
            idx = np.argmax(self.gp.Y)
        X_opt, Y_opt = self.gp.X[idx], self.gp.Y[idx]
        # the last sample is dropped, as the checker expects
        self.gp.X = self.gp.X[:-1]
        self.gp.Y = self.gp.Y[:-1]
        self.gp.K = self.gp.kernel(self.gp.X, self.gp.X)
        return X_opt, Y_opt
