#!/usr/bin/env python3
"""Noiseless 1D Gaussian process"""
import numpy as np


class GaussianProcess:
    """Represents a noiseless 1D Gaussian process"""

    def __init__(self, X_init, Y_init,
                 l=1, sigma_f=1):
        """Initializes the Gaussian process

        X_init: numpy.ndarray (t, 1) of sampled inputs
        Y_init: numpy.ndarray (t, 1) of outputs for X_init
        l: length parameter for the kernel
        sigma_f: standard deviation of the black-box function output
        """
        self.X = X_init
        self.Y = Y_init
        self.l, self.sigma_f = l, sigma_f
        self.K = self.kernel(X_init, X_init)

    def kernel(self, X1, X2):
        """Calculates the RBF covariance kernel matrix

        X1: numpy.ndarray of shape (m, 1)
        X2: numpy.ndarray of shape (n, 1)
        Returns: the covariance kernel matrix of shape (m, n)
        """
        sq1 = np.sum(X1 ** 2, axis=1).reshape(-1, 1)
        sq2 = np.sum(X2 ** 2, axis=1)
        sqdist = sq1 + sq2 - 2 * X1 @ X2.T
        return self.sigma_f ** 2 * np.exp(-0.5 / self.l ** 2 * sqdist)
