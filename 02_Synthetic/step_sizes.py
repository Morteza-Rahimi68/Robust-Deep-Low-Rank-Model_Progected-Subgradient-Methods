"""Unnormalized shifted diminishing step sizes, indexed by k=0,1,... .

alpha_0 is the NUMERATOR SCALE, as in the original scripts. Its numerical
value is not always the actual step at iteration 0.  Record alpha(0).
"""
import math

def get_step_size(method, k, alpha_0, k_0=None, q=0.996):
    method = method.lower()
    if k < 0 or alpha_0 <= 0:
        raise ValueError('k must be nonnegative and alpha_0 must be positive')
    if method == 'geo':
        if not 0 < q < 1:
            raise ValueError('geo requires 0 < q < 1')
        return alpha_0 * q ** k
    if k_0 is None:
        k_0 = 1 if method == 'pol' else math.e
    if method == 'pol':
        if k_0 <= 0: raise ValueError('pol requires k_0>0')
        return alpha_0 / math.sqrt(k + k_0)
    if method in ('log', 'log-lin'):
        if k_0 <= 1: raise ValueError('log schedules require k_0>1')
        t = k + k_0
        return alpha_0/math.log(t) if method == 'log' else alpha_0/(t*math.log(t))
    raise ValueError('Unknown method '+str(method))
