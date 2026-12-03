#!/usr/bin/env python3
"""Bayesian optimization on a noiseless 1D Gaussian process"""
import numpy as np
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
