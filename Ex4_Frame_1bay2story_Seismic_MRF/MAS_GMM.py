# -*- coding: utf-8 -*-
"""
Created on Sun May 25 02:05:59 2025

@author: อาณัติ
"""

import numpy as np
from scipy.stats import norm

def pi_prop_gmm(gmm):
    sample, _ = gmm.sample(1)
    return sample.flatten()

def MAS_GMM(theta_i, gmm, g, b, mma, gval_old):
    n = len(theta_i)

    if mma == 1:
        raise NotImplementedError("GMM proposal currently supports only mma = 0")
    else:
        hat_xi = pi_prop_gmm(gmm)
        log_num = gmm.score_samples(hat_xi.reshape(1, -1))[0]
        log_den = gmm.score_samples(theta_i.reshape(1, -1))[0]
        r = log_num - log_den
        if np.log(np.random.rand()) <= r:
            xi = hat_xi
            accept = 1
        else:
            xi = theta_i
            accept = 0

    if accept == 1:
        gval = g(xi)
        if gval >= b:
            return xi, gval
        else:
            return theta_i, gval_old
    else:
        return theta_i, gval_old

