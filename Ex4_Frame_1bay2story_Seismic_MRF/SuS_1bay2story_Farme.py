import numpy as np
import time
from ERADist import ERADist
from ERANataf import ERANataf
# from Frame_1bay_2story_probabilistic import Frame_1bay_2story_probabilistic
from Frame_1bay_2story_probabilistic_ver2 import Frame_1bay_2story_probabilistic_ver2
from SuS import SuS

def SuS_1bay2story_Frame(A):
    # Define prior distributions for E_0_c, E_0_b, F_y_c, F_y_b, eta_c, eta_b, P1, P2
    params = {
        'E_0_c':  (2e8,    0.1 * 2e8),   # Elastic modulus of column
        'E_0_b':  (2e8,    0.1 * 2e8),
        'F_y_c':  (345000, 0.1 * 345000),# Yield stress of column
        'F_y_b':  (345000, 0.1 * 345000),
        'eta_b':  (0.01,   0.05 * 0.01),
        'eta_c':  (0.01,   0.05 * 0.01), # Hardening ratio of column
        'P1':     (500,    0.15 * 500),
        'P2':     (500,    0.15 * 500),
        'd':      (0.02,   0.07 * 0.02)
    }

    # Construct ERADist objects for each random variable
    dist_X = [ERADist('lognormal', 'MOM', [mean, std]) for mean, std in params.values()]

    # Correlation matrix (identity for independent variables)
    R = np.eye(len(dist_X))
    
    # Create a Nataf transformation object
    prior_pdf = ERANataf(dist_X, R)

    # Measured displacement at key points
    f_tilde = np.full(9, 0.18)  #3%--->0.03*6=0.18 m Vectorized form

    # Define structural response function (displacement v3)
    f = lambda x: Frame_1bay_2story_probabilistic_ver2(A, x[0, 0], x[0, 1], x[0, 2], x[0, 3], x[0, 4], x[0, 5], x[0, 6], x[0, 7], x[0, 8])

   # Measure-of-fit function (vectorized for efficiency)
    g = lambda x: np.sum(1 - (f(x) / f_tilde))
    #g = lambda x: 1 - (f(x) / np.mean(f_tilde))

    # Subset Simulation parameters
    N = 500      # Number of samples per level
    p0 = 0.1      # Probability of each subset
    samples_return = 1  # Return only final sample set

    print('\n\nSUBSET SIMULATION: ')
    Pf_SuS, delta_SuS, *_ = SuS(N, p0, g, prior_pdf, samples_return)

    return Pf_SuS

# # Run simulation with optimized truss areas
# #%%
# #max_displacement  0.13478743208542393
# beam_row = 98  #Row number for beam  
# column_row = 110 #Row number for column
# A=[beam_row,column_row]
# # Probability of Failure: 0.000390 [7,1]max_displacement  0.13461907602749554
# # Execution Time: 616.929 seconds
# # Probability of Failure: 0.000524
# # Execution Time: 1280.675 seconds
# # Probability of Failure: 0.000982 [96,99]
# # Execution Time: 923.579 seconds

# #%%
beam_row = 96  #Row number for beam  
column_row = 99 #Row number for column
A=[beam_row,column_row]
start = time.time()
Pf_SuS = SuS_1bay2story_Frame(A)
end = time.time()

print(f'Probability of Failure: {Pf_SuS:.6f}')
print(f'Execution Time: {round(end - start, 3)} seconds')
