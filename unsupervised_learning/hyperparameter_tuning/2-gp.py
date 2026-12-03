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

    def predict(self, X_s):
        """Predicts the mean and variance of points in the GP

        X_s: numpy.ndarray of shape (s, 1) of points to predict
        Returns: mu, sigma
            mu: numpy.ndarray (s,) of means for each point
            sigma: numpy.ndarray (s,) of variances for each point
        """
        K_s = self.kernel(self.X, X_s)
        K_ss = self.kernel(X_s, X_s)
        K_inv = np.linalg.inv(self.K)
        mu = (K_s.T @ K_inv @ self.Y).reshape(-1)
        sigma = np.diag(K_ss - K_s.T @ K_inv @ K_s)
        return mu, sigma

    def update(self, X_new, Y_new):
        """Updates the GP with a new sample point

        X_new: numpy.ndarray of shape (1,) of the new sample point
        Y_new: numpy.ndarray of shape (1,) of the new function value
        """
        self.X = np.concatenate((self.X, X_new.reshape(-1, 1)), axis=0)
        self.Y = np.concatenate((self.Y, Y_new.reshape(-1, 1)), axis=0)
        self.K = self.kernel(self.X, self.X)
