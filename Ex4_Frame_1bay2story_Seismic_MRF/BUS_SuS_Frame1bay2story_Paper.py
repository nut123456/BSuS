# -*- coding: utf-8 -*-
"""
Author and programmer: 
Mr. Arnut Sutha
Center of Excellence in Applied Mechanics and Structures, Department of Civil 
Engineering, Chulalongkorn University, 10330 Bangkok, Thailand
e-mail:       mynut2009@gmail.com
Researchgate: https://www.researchgate.net/profile/Arnut_Sutha
"""

import numpy as np
import time
import scipy as sp
import scipy.stats as stats
from ERADist import ERADist
from ERANataf import ERANataf
from BUS_SuS import BUS_SuS
from BSuS_MAS_GMM_Early_stop import BSuS_MAS_GM
from Frame_1bay_2story_probabilistic import Frame_1bay_2story_probabilistic

# =================================================================
def BUS_SuS_1bay2story_Frame(A, NN):
    """
    Runs BUS–SuS for the 1-bay 2-story frame and returns Pf only.
    """
    # ------------------ Prior (independent lognormals) ------------------
    mod_nor_E_0_c = 2e8   # mode of the normal 
    std_nor_E_0_c = 0.1*mod_nor_E_0_c   # std of the normal 
    mod_nor_E_0_b = 2e8   # mode of the normal 
    std_nor_E_0_b = 0.1*mod_nor_E_0_b   # std of the normal 
    
    mod_nor_F_y_c = 345000   # mode of the  normal 
    std_nor_F_y_c = 0.1*mod_nor_F_y_c   # std of the    normal 
    
    mod_nor_F_y_b = 345000   # mode of the  normal 
    std_nor_F_y_b = 0.1*mod_nor_F_y_b   # std of the    normal 
    
    mod_nor_eta_b = 0.01   # mode of the  normal 
    std_nor_eta_b = 0.05*mod_nor_eta_b
    
    mod_nor_eta_c  = 0.01   # mode of the    normal 
    std_nor_eta_c  = 0.05*mod_nor_eta_c   # std of the    normal 
    
    mod_nor_P1 = 500   # mode of the    normal 
    std_nor_P1  = 0.15*mod_nor_P1   # std of the   gnormal 
    mod_nor_P2 = 500   # mode of the    normal 
    std_nor_P2  = 0.15*mod_nor_P2   # std of the   gnormal 
    
    mod_nor_d = 0.02   # mode of the    normal 
    std_nor_d  = 0.07*mod_nor_d   # std of the   gnormal 

#=================================================================
# definition of the random variables
    n       = 9   # number of random variables (dimensions)
    dist_E_0_c= ERADist('lognormal','MOM',  [mod_nor_E_0_c, std_nor_E_0_c]) 
    dist_E_0_b= ERADist('lognormal','MOM',  [mod_nor_E_0_b, std_nor_E_0_b])
    
    dist_F_y_c= ERADist('lognormal','MOM', [mod_nor_F_y_c, std_nor_F_y_c]) 
    dist_F_y_b= ERADist('lognormal','MOM', [mod_nor_F_y_b, std_nor_F_y_b]) 
    dist_eta_b= ERADist('lognormal','MOM',[mod_nor_eta_b, std_nor_eta_b])
    dist_eta_c= ERADist('lognormal','MOM',[mod_nor_eta_c, std_nor_eta_c])
    dist_P1= ERADist('lognormal','MOM',[mod_nor_P1, std_nor_P1])
    dist_P2= ERADist('lognormal','MOM',[mod_nor_P2, std_nor_P2])
    dist_d= ERADist('lognormal','MOM',[mod_nor_d, std_nor_d] )#[mu_L,std_L]           [mod_nor_L, std_nor_L]
 
# distributions
    dist_X = [dist_E_0_c,dist_E_0_b, dist_F_y_c,dist_F_y_b,dist_eta_b,dist_eta_c,dist_P1,dist_P2,dist_d]

# correlation matrix
    R = np.eye(n)   # independent case

# object with distribution information
    prior_pdf = ERANataf(dist_X, R)

#===========================================================================================================================================#
# likelihood function                                                                                                                       #
    #lam=1                                                                                                                                   #
    i       = 9           #11-12 #9 : BSuS_MAS_GM
    var_eps = 0.5**(i-1)         # variance of the prediction error
    f_tilde = np.array([0.18,0.18,0.18,0.18,0.18,0.18,0.18,0.18,0.18])       # measured displacement [0.18 m]
    
    f = lambda x: Frame_1bay_2story_probabilistic(A,x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8])                   #                                                               
    J = lambda x:np.sum((((f(x)**2)/f_tilde**2) - 1)**2)
# likelihood function
    likelihood     = lambda x: np.exp(-J(x)/(2*var_eps))
    log_likelihood = lambda x: -J(x)/(2*var_eps)                                                                          
#========================================================================================================================================== #
# find scale constant c
    method = 1
# use MLE to find c
    if method == 1:    
        f_start = np.log(np.array([mod_nor_E_0_c,mod_nor_E_0_b, mod_nor_F_y_c,mod_nor_F_y_b,mod_nor_eta_b,mod_nor_eta_c,mod_nor_P1,mod_nor_P2,mod_nor_d])) #mod_nor_Fz3
        fun     = lambda lnF: -log_likelihood(np.exp(lnF))                  #-log_likelihood(np.exp(lnF)) 
        MLE_ln  = sp.optimize.fmin(func=fun, x0=f_start)
        MLE     = np.exp(MLE_ln)   # likelihood(MLE) = 1
        c       =1/likelihood(MLE)                                                    # 1/likelihood(MLE)
          
    else:
        raise RuntimeError('Finding the scale constant c requires -method- 1, 2 or 3')
#=================================================================
# BUS-SuS step
    N  = int(NN)    # number of samples per level 1000
    p0 = 0.1         # probability of each subset
   # print('\nBUS with SUBSET SIMULATION: \n')
   #BUS_SuS_test_New: J = lambda x:np.sum((((f(x)**1)/f_tilde**1) - 1)**2): i = 12  
   #BUS_SuS: J = lambda x:np.sum((((f(x)**2)/f_tilde**2) - 1)**2) #11-12
    #h, samplesU, samplesX, logcE, sigma = BUS_SuS_test_New(N, p0, c, log_likelihood, prior_pdf)
   #h, samplesU, samplesX, logcE, sigma = BUS_SuS(N, p0, c, log_likelihood, prior_pdf)
    h, samplesU, samplesX, logcE, sigma = BSuS_MAS_GM(N, p0, c, log_likelihood, prior_pdf)

    Pf = float(np.exp(logcE))
    return Pf

# =================================================================
# Sweep N = 100..3000 step 100
if __name__ == "__main__":

    def sweep_over_N(areas, N_list, reps=1, save_csv=True,
                     csv_name="Pf_vs_N_BSuS_MAS_GM.csv", make_plot=True):
        results = {"N": [], "rep": [], "Pf": [], "time_sec": []}

        for N in N_list:
            for r in range(1, reps+1):
                t0 = time.time()
                Pf = BUS_SuS_1bay2story_Frame(areas, N)
                elapsed = time.time() - t0

                results["N"].append(int(N))
                results["rep"].append(int(r))
                results["Pf"].append(float(Pf))
                results["time_sec"].append(float(elapsed))

                print(f"N={N:4d} | rep={r} | Pf={Pf:.6e} | time={elapsed:.2f}s")

        # Aggregate by N
        Ns = sorted(set(results["N"]))
        agg = {
            "N": np.array(Ns, dtype=int),
            "Pf_mean": np.zeros(len(Ns)),
            "Pf_std":  np.zeros(len(Ns)),
            "time_mean": np.zeros(len(Ns)),
            "time_std":  np.zeros(len(Ns)),
        }
        for iN, N in enumerate(Ns):
            idx = [k for k, v in enumerate(results["N"]) if v == N]
            Pf_vals = np.array([results["Pf"][k] for k in idx], dtype=float)
            t_vals  = np.array([results["time_sec"][k] for k in idx], dtype=float)
            agg["Pf_mean"][iN]   = Pf_vals.mean()
            agg["Pf_std"][iN]    = Pf_vals.std(ddof=1) if len(Pf_vals) > 1 else 0.0
            agg["time_mean"][iN] = t_vals.mean()
            agg["time_std"][iN]  = t_vals.std(ddof=1) if len(t_vals) > 1 else 0.0

        # Save CSVs
        if save_csv:
            try:
                import pandas as pd
                df_detail = pd.DataFrame(results)
                df_agg    = pd.DataFrame(agg)
                detail_name = csv_name.replace(".csv", "_detail.csv")
                df_detail.to_csv(detail_name, index=False)
                df_agg.to_csv(csv_name, index=False)
                print(f"\nSaved: {csv_name} and {detail_name}")
            except Exception as e:
                print(f"CSV save skipped: {e}")

        # Plot (optional)
        if make_plot:
            try:
                import matplotlib.pyplot as plt
                plt.figure()
                plt.plot(agg["N"], agg["Pf_mean"], marker='o')
                plt.xlabel("N per level"); plt.ylabel("Pf")
                plt.title("BUS–SuS: Pf vs N per level")
                plt.grid(True, linestyle='--', linewidth=0.5)
                plt.show()
            except Exception as e:
                print(f"Plot skipped: {e}")

        return results, agg

    def run_sweep():
        beam_row   = 96
        column_row = 99
        A = [beam_row, column_row]
        N_list = list(range(100, 3001, 100))
        return sweep_over_N(A, N_list, reps=1, save_csv=True,
                            csv_name="Pf_vs_N_96_99_BSuS_MAS_GM.csv", make_plot=True)

    # >>> Run it
    results, agg = run_sweep()
    # Ref: Pf=0.00113; A = [96, 99]

