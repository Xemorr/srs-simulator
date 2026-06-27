from __future__ import annotations

import math
from typing import Tuple


def norm_pdf(x: float) -> float:
    return math.exp(-(x**2) / 2) / math.sqrt(2 * math.pi)


def norm_cdf(x: float) -> float:
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0


def v_function(t: float, epsilon: float) -> float:
    return norm_pdf(t - epsilon) / norm_cdf(t - epsilon)


def w_function(t: float, epsilon: float) -> float:
    v = v_function(t, epsilon)
    return v * (v + t - epsilon)


def trueskill_update(
    mu1: float, sigma1: float, mu2: float, sigma2: float, win: bool, beta: float = 4.167
) -> Tuple[float, float, float, float]:
    """
    Simple TrueSkill update for 1v1 match.
    mu1, sigma1: Winner (if win=True) or Player 1
    mu2, sigma2: Loser (if win=True) or Player 2
    """
    c = math.sqrt(sigma1**2 + sigma2**2 + 2 * beta**2)
    if win:
        t = (mu1 - mu2) / c
        v = v_function(t, 0)
        w = w_function(t, 0)
        mu1_new = mu1 + (sigma1**2 / c) * v
        mu2_new = mu2 - (sigma2**2 / c) * v
        sigma1_new = sigma1 * math.sqrt(1 - (sigma1**2 / c**2) * w)
        sigma2_new = sigma2 * math.sqrt(1 - (sigma2**2 / c**2) * w)
    else:
        # mu2 wins
        t = (mu2 - mu1) / c
        v = v_function(t, 0)
        w = w_function(t, 0)
        mu2_new = mu2 + (sigma2**2 / c) * v
        mu1_new = mu1 - (sigma1**2 / c) * v
        sigma2_new = sigma2 * math.sqrt(1 - (sigma2**2 / c**2) * w)
        sigma1_new = sigma1 * math.sqrt(1 - (sigma1**2 / c**2) * w)

    return mu1_new, sigma1_new, mu2_new, sigma2_new


def fsrs_difficulty_to_mu(d: float) -> float:
    # Map FSRS d [1, 10] to TrueSkill mu [40, 10]
    # Easy (d=1) -> mu=40, Hard (d=10) -> mu=10
    return 40.0 - (d - 1.0) * (30.0 / 9.0)


def mu_to_fsrs_difficulty(mu: float) -> float:
    # Inverse map: mu=40 -> d=1, mu=10 -> d=10
    d = 1.0 + (40.0 - mu) * (9.0 / 30.0)
    return max(1.0, min(10.0, d))
