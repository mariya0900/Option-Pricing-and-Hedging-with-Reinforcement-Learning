import numpy as np

from DP_QLBS import qlbs_dp

def generate_off_policy_data(S, a_dp, K, r, dt, lam, eta=0.15):
    
    #generates off-policy dataset using uniform noise.
    #a_data = a* * U[1 - eta, 1 + eta]
    
    #print(eta)
    N = S.shape[0] - 1
    M = S.shape[1]
    gamma = np.exp(-r * dt)
    
    noise_multiplier = np.random.uniform(1 - eta, 1 + eta, size=(N + 1, M))
    a_data = a_dp * noise_multiplier
    
    # ensure terminal action remains exactly 0
    a_data[N, :] = 0.0
    
    Pi_data = np.zeros((N + 1, M))
    R_data = np.zeros((N + 1, M))
    
    # terminal conditions 
    Pi_data[N] = np.maximum(K - S[N], 0)
    R_data[N] = -lam * np.var(Pi_data[N])
    
    # backward loop to calculate the realized portfolio and rewards
    for t in range(N - 1, -1, -1):
        dS = S[t+1] - S[t] * np.exp(r * dt)
        dS_hat = dS - np.mean(dS)
        
        # portfolio update uses the noisy off-policy action
        Pi_data[t] = gamma * (Pi_data[t+1] - a_data[t] * dS)
        Pi_hat = Pi_data[t+1] - np.mean(Pi_data[t+1])
        
        R_data[t] = gamma * a_data[t] * dS - lam * gamma**2 * (
            Pi_hat**2 - 2 * a_data[t] * dS_hat * Pi_hat + (a_data[t]**2) * (dS_hat**2)
        )
        
    return a_data, R_data, Pi_data

S_mat, X_mat, a_mat, Pi_mat, R_mat, Q_mat, X_min, X_max, Q_N = qlbs_dp(
        S0=100, K=100, T=1.0, r=0.03, mu=0.05, sigma=0.15, 
        N=24, M=50000, lam=0.001, num_basis=12
    )