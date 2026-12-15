# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Pure-numpy implementation of CMA-ES following Appendix A (Figure 6) of
'The CMA Evolution Strategy: A Tutorial' by Nikolaus Hansen (2016).

References to equations and tables refer to that document.
"""

import math
import numpy as np


class CmaES:
    """(mu/mu_W, lambda)-CMA Evolution Strategy.

    Implements the full algorithm from Figure 6 (Appendix A):
      - Sampling (Eq 38-40)
      - Selection and weighted recombination (Eq 41-42)
      - Cumulative step-size adaptation / CSA (Eq 43-44)
      - Covariance matrix adaptation with rank-1 and rank-mu updates (Eq 45-47)
      - Default parameters from Table 1 (Eq 48-58)
    """

    def __init__(self, mean_init, sigma_init, n, lambda_=None, seed=None):
        """
        :param mean_init: np.ndarray (n,), initial distribution mean
        :param sigma_init: float > 0, initial global step size
        :param n: int, search space dimensionality
        :param lambda_: int or None, population size. None => default from Eq 48
        :param seed: int or None, random seed
        """
        self.n = n
        self.m = np.array(mean_init, dtype=float).copy()
        self.sigma = float(sigma_init)
        self.rng = np.random.default_rng(seed)
        self.g = 0  # generation counter

        # --- Default strategy parameters (Table 1, Eq 48-58) ---

        # Eq 48: population size
        self.lambda_ = lambda_ if lambda_ is not None else 4 + int(3 * math.log(n))

        # Eq 49: number of parents (positive weights)
        self.mu = self.lambda_ // 2

        # Eq 49: preliminary weights (log-linear)
        raw_w = np.array([math.log((self.lambda_ + 1) / 2) - math.log(i + 1)
                          for i in range(self.lambda_)])

        # Positive weights (top mu) normalized to sum to 1
        pos_w = raw_w[:self.mu]
        pos_w = pos_w / pos_w.sum()

        # Eq 8: variance effective selection mass
        self.mu_eff = 1.0 / np.sum(pos_w ** 2)

        # Eq 55: step-size control
        self.c_sigma = (self.mu_eff + 2) / (n + self.mu_eff + 5)
        self.d_sigma = (1 + 2 * max(0, math.sqrt((self.mu_eff - 1) / (n + 1)) - 1)
                        + self.c_sigma)

        # Eq 56: cumulation for covariance
        self.c_c = (4 + self.mu_eff / n) / (n + 4 + 2 * self.mu_eff / n)

        # Eq 57-58: learning rates for covariance
        alpha_cov = 2.0
        self.c_1 = alpha_cov / ((n + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(1 - self.c_1,
                        alpha_cov * (self.mu_eff - 2 + 1 / self.mu_eff)
                        / ((n + 2) ** 2 + alpha_cov * self.mu_eff / 2))

        # Store final positive recombination weights
        self.weights = pos_w  # (mu,)

        # Mean learning rate
        self.c_m = 1.0

        # Expected length of N(0,I) vector
        self.E_N01 = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))

        # --- Initialize dynamic state ---

        # Evolution paths
        self.p_sigma = np.zeros(n)
        self.p_c = np.zeros(n)

        # Covariance matrix and its decomposition
        self.C = np.eye(n)
        self.B = np.eye(n)
        self.D = np.ones(n)
        self._eigen_updated_at = 0

        # Tracking
        self.best_fitness_history = []
        self._y = None  # stored from ask() for tell()

    def ask(self):
        """Sample lambda offspring from the current distribution.

        Implements Eq 38-40:
            z_k ~ N(0, I)
            y_k = B * D * z_k  ~ N(0, C)
            x_k = m + sigma * y_k  ~ N(m, sigma^2 * C)

        :return: np.ndarray (lambda_, n)
        """
        # Lazy eigendecomposition (Appendix B.2)
        decomp_interval = max(1, int(1.0 / (self.c_1 + self.c_mu) / self.n / 10))
        if self.g - self._eigen_updated_at >= decomp_interval or self.g == 0:
            self._update_eigen()

        # Eq 38: z_k ~ N(0, I)
        z = self.rng.standard_normal((self.lambda_, self.n))  # (lambda_, n)

        # Eq 39: y_k = B * diag(D) * z_k
        # (B * D) is (n, n), z.T is (n, lambda_)
        BD = self.B * self.D  # (n, n) broadcast: B[:, j] * D[j]
        self._y = (BD @ z.T).T  # (lambda_, n)

        # Eq 40: x_k = m + sigma * y_k
        x = self.m + self.sigma * self._y
        return x

    def tell(self, x, f_values):
        """Update the distribution given fitness evaluations.

        Implements Eq 41-47 (selection, mean update, CSA, covariance adaptation).

        :param x: np.ndarray (lambda_, n), the population from ask()
        :param f_values: np.ndarray (lambda_,), fitness values (lower is better)
        """
        # Sort by fitness (ascending = best first)
        order = np.argsort(f_values)

        # Selected y vectors: top mu individuals (Eq 41)
        y_sel = self._y[order[:self.mu]]  # (mu, n)

        # Weighted recombination: <y>_w (Eq 41)
        y_w = self.weights @ y_sel  # (n,)

        # --- Mean update (Eq 42) ---
        self.m = self.m + self.c_m * self.sigma * y_w

        # --- Step-size control (Eq 43-44) ---
        # C^{-1/2} * y_w = B * diag(1/D) * B^T * y_w
        C_inv_sqrt_y_w = self.B @ (((self.B.T @ y_w) / self.D))

        self.p_sigma = ((1 - self.c_sigma) * self.p_sigma
                        + math.sqrt(self.c_sigma * (2 - self.c_sigma) * self.mu_eff)
                        * C_inv_sqrt_y_w)  # Eq 43

        p_sigma_norm = np.linalg.norm(self.p_sigma)

        self.sigma *= math.exp(
            (self.c_sigma / self.d_sigma)
            * (p_sigma_norm / self.E_N01 - 1))  # Eq 44

        # --- Covariance matrix adaptation (Eq 45-47) ---
        # h_sigma indicator (stalling detection)
        lhs = p_sigma_norm / math.sqrt(
            1 - (1 - self.c_sigma) ** (2 * (self.g + 1)))
        rhs = (1.4 + 2.0 / (self.n + 1)) * self.E_N01
        h_sigma = 1.0 if lhs < rhs else 0.0

        # Eq 45: evolution path for covariance
        self.p_c = ((1 - self.c_c) * self.p_c
                     + h_sigma
                     * math.sqrt(self.c_c * (2 - self.c_c) * self.mu_eff)
                     * y_w)

        # delta(h_sigma) correction
        delta_h = (1 - h_sigma) * self.c_c * (2 - self.c_c)

        # Rank-one update: p_c * p_c^T
        rank_one = np.outer(self.p_c, self.p_c)

        # Rank-mu update: sum w_i * y_{i:lambda} * y_{i:lambda}^T (Eq 47)
        rank_mu = np.zeros((self.n, self.n))
        for i in range(self.mu):
            rank_mu += self.weights[i] * np.outer(y_sel[i], y_sel[i])

        # Eq 47: full covariance update
        self.C = ((1 + self.c_1 * delta_h - self.c_1 - self.c_mu) * self.C
                  + self.c_1 * rank_one
                  + self.c_mu * rank_mu)

        # Symmetrize (numerical safety)
        self.C = 0.5 * (self.C + self.C.T)

        # Track best fitness
        self.best_fitness_history.append(float(f_values[order[0]]))

        self.g += 1

    def should_stop(self, max_iter, tol_fun=1e-12, tol_x=1e-12):
        """Check termination criteria (Section B.3).

        :return: (bool, reason_string)
        """
        # MaxIter
        if self.g >= max_iter:
            return True, "max_iter"

        # TolFun: range of recent best fitness values is below threshold
        window = 10 + int(math.ceil(30 * self.n / self.lambda_))
        if len(self.best_fitness_history) > window:
            recent = self.best_fitness_history[-window:]
            if max(recent) - min(recent) < tol_fun:
                return True, "tol_fun"

        # TolX: all std devs and evolution path components are tiny
        sigma_std = self.sigma * np.sqrt(np.maximum(np.diag(self.C), 0))
        sigma_pc = self.sigma * np.abs(self.p_c)
        if np.all(sigma_std < tol_x) and np.all(sigma_pc < tol_x):
            return True, "tol_x"

        # ConditionCov: condition number of C too large
        if len(self.D) > 0 and self.D.max() / max(self.D.min(), 1e-20) > 1e7:
            return True, "condition_cov"

        # NoEffectAxis: perturbation along a principal axis has no effect
        if self.g > 0:
            i = self.g % self.n
            perturbation = 0.1 * self.sigma * self.D[i] * self.B[:, i]
            if np.allclose(self.m, self.m + perturbation):
                return True, "no_effect_axis"

        return False, ""

    def optimize(self, objective_fn, max_iter=300, tol_fun=1e-12, tol_x=1e-12,
                 verbose=False):
        """Run CMA-ES until termination.

        :param objective_fn: callable(population: ndarray(lambda_,n)) -> ndarray(lambda_,)
        :param max_iter: int, max generations
        :param tol_fun: float, fitness range convergence threshold
        :param tol_x: float, search space convergence threshold
        :param verbose: bool, print progress
        :return: dict with 'x_best', 'f_best', 'generations', 'stop_reason'
        """
        best_x = self.m.copy()
        best_f = float('inf')

        while True:
            stop, reason = self.should_stop(max_iter, tol_fun, tol_x)
            if stop:
                break

            # Sample
            population = self.ask()

            # Evaluate
            f_values = objective_fn(population)

            # Track best
            idx_best = np.argmin(f_values)
            if f_values[idx_best] < best_f:
                best_f = float(f_values[idx_best])
                best_x = population[idx_best].copy()

            if verbose and self.g % 20 == 0:
                print(f"  gen {self.g:4d}: best_f={best_f:.6f}  "
                      f"sigma={self.sigma:.4e}  "
                      f"cond={self.D.max() / max(self.D.min(), 1e-20):.1f}",
                      flush=True)

            # Update distribution
            self.tell(population, f_values)

        if verbose:
            print(f"  stopped: {reason} at gen {self.g}", flush=True)

        return {
            'x_best': best_x,
            'f_best': best_f,
            'generations': self.g,
            'stop_reason': reason,
        }

    def _update_eigen(self):
        """Eigendecomposition of C = B * diag(D^2) * B^T."""
        eigvals, self.B = np.linalg.eigh(self.C)
        eigvals = np.maximum(eigvals, 1e-20)  # numerical safety
        self.D = np.sqrt(eigvals)
        self._eigen_updated_at = self.g
