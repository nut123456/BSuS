import numpy as np
import time
import scipy as sp
import scipy.stats as stats
from ERADist import ERADist
from ERANataf import ERANataf
from BUS_SuS import BUS_SuS
#from BUS_SuS_MAS_GMM import BUS_SuS_MAS_GMM
#from BUS_SuS_MAS_GMM_k_gmm import BUS_SuS_MAS_GMM
from BUS_SuS_MAS_GMM_Early_stop import BUS_SuS_MAS_GMM
from Frame_1bay_2story_probabilistic_ver2 import Frame_1bay_2story_probabilistic_ver2

start = time.time()
#=================================================================
def BUS_SuS_1bay2story_Frame(A,NN):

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
    i       = 11           #11-12 #9 : BSuS_MAS_GM
    var_eps = 0.5**(i-1)         # variance of the prediction error
    f_tilde = np.array([0.18,0.18,0.18,0.18,0.18,0.18,0.18,0.18,0.18])       # measured displacement [0.18 m]
    
    f = lambda x: Frame_1bay_2story_probabilistic_ver2(A,x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8])                   #

    #J = lambda x: np.sum((((f(x))-f_tilde)**2))                                                                          #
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
    #h, samplesU, samplesX, logcE, sigma = BUS_SuS_MAS_GMM(N, p0, c, log_likelihood, prior_pdf)
    h, samplesU, samplesX, logcE, sigma = BUS_SuS_MAS_GMM(N, p0, c, log_likelihood, prior_pdf)

    return logcE
#=================================================================
#%%
beam_row   =96#96 Row number for beam
column_row =99  #99 Row number for column
# # # #Define input parameters
A=[beam_row,column_row]
#%%
NN=500
logcE =BUS_SuS_1bay2story_Frame(A,NN)
beta    = 3
# show results
print('Model evidence aBUS-SuS(Result, (True) =, 0.00113) =', np.exp(logcE), '\n')
# print('\nExact model evidence(True) =', 0.00113)


end = time.time()
print('Time',round((end - start),3),'Second')

#Exact model evidence(True) = 0.00118 Time 894.627 Second BUS_SuS(NN=300)
#Time 1179.477 Second Exact model evidence(True) = 0.00113 BUS_SuS(NN=500) i = 9 
# Time 727.153 Second Exact model evidence(True) = 0.00113 BUS_SuS_MAS_GMM(NN=500) i = 9 

