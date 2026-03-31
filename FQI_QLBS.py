import numpy as np
from DP_QLBS import bs_put_price, get_bs_deltas, get_bs_prices, get_bspline_basis, qlbs_dp
import matplotlib.pyplot as plt

from FQI_off_policy import generate_off_policy_data
from plots import plot_QLBS_FQI_actions_Q, plot_cross_sectional_hedges, plot_cross_sectional_prices, plot_hedge_comparison




def fqi_off_policy(X_data, a_data, R_data, gamma, X_min, X_max, Q_N, num_basis=12):
    
    N = X_data.shape[0] - 1
    M_paths = X_data.shape[1]
    
    Q_fqi = np.zeros((N + 1, M_paths))
    w_fqi = {}
    
    Q_fqi[N] = Q_N
    
    # backward FQI Loop 
    for t in range(N - 1, -1, -1):
        X_t = X_data[t]
        a_t = a_data[t]
        R_t = R_data[t]
        
        Phi_t = get_bspline_basis(X_t, X_min, X_max, num_basis)
        
        # construct the U matrix (Eq. 10.59)
        #is this also Ksi?
        U_t = np.hstack([
            Phi_t, 
            a_t[:, None] * Phi_t, 
            0.5* (a_t[:, None]**2) * Phi_t
        ])
        
        target_Y = R_t + gamma * Q_fqi[t+1]
        
        # construct S and M matrices (Eq. 10.63 & 10.64)
        S_mat = U_t.T @ U_t
        M_vec = U_t.T @ target_Y
        
        # solve for the expanded weights w_t (Eq. 10.65)
        w_t = np.linalg.pinv(S_mat) @ M_vec
        w_fqi[t] = w_t
        
        # reconstruct the Q-values for this step using U
        #is this Q*(X, a) from Eq. 10.59?
        Q_fqi[t] = U_t @ w_t
        
    return Q_fqi, w_fqi

def plot_price_vs_hedging_frequency(S0, K, T, r, mu, sigma, M, lam, eta, N_values):
    
    #runs the DP and FQI algorithms across different hedging frequencies (N steps)
    #and plots their t=0 Ask Prices against the theoretical BSM baseline.
    
    print("--- Running Hedging Frequency Convergence Experiment ---")
    
    # 1. Calculate the Continuous BSM Price (Independent of N)
    bs_price = bs_put_price(S0, K, T, r, sigma)
    print(f"Theoretical BSM Price (Continuous): {bs_price:.4f}\n")
    
    dp_prices = []
    fqi_prices = []
    
    # iterate through each hedging frequencies
    for N in N_values:
        print(f"Evaluating N = {N} hedging steps...")
        dt = T / N
        gamma = np.exp(-r * dt)
        
        # -- Run Dynamic Programming --
        S_dp, X_dp, a_dp, Pi_dp, R_dp, Q_dp, X_min, X_max, Q_N = qlbs_dp(
            S0=S0, K=K, T=T, r=r, mu=mu, sigma=sigma, 
            N=N, M=M, lam=lam, num_basis=12
        )
        dp_price = np.mean(-Q_dp[0])
        dp_prices.append(dp_price)
        
        # -- Run Off-Policy FQI --
        a_off_policy, R_off_policy, Pi_off_policy = generate_off_policy_data(
            S_dp, a_dp, K, r, dt, lam, eta=eta
        )
        Q_N_fqi = -Pi_off_policy[N] + R_off_policy[N]
        
        Q_opt, omega_fqi = fqi_off_policy(
            X_dp, a_off_policy, R_off_policy, gamma, X_min, X_max, Q_N_fqi
        )
        fqi_price = np.mean(-Q_opt[0])
        fqi_prices.append(fqi_price)
        
        print(f"  -> DP Price: {dp_price:.4f} | FQI Price: {fqi_price:.4f}\n")

    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.scatter(N_values, dp_prices, marker='o', color='blue', label='DP Ask Price')
    ax.scatter(N_values, fqi_prices, marker='x', color='red', label='FQI Ask Price')
    ax.axhline(y=bs_price, color='green', linestyle='-', linewidth=2, label='Continuous BSM Price')
    
    custom_labels = []
    for n in N_values:
        if n == 2: custom_labels.append("2\n(Semi-Annual)")
        elif n == 12: custom_labels.append("12\n(Monthly)")
        elif n == 24: custom_labels.append("24\n(Bi-Weekly)")
        elif n == 52: custom_labels.append("52\n(Weekly)")
        else: custom_labels.append(str(n))
        
    ax.set_xticks(N_values)
    ax.set_xticklabels(custom_labels)
    
    ax.set_title("QLBS Option Ask Price vs. Hedging Frequency ($N$)", fontsize=14)
    ax.set_xlabel("Number of Hedging Steps ($N$)", fontsize=12)
    ax.set_ylabel("Option Ask Price at $t=0$", fontsize=12)
    
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    plt.show()

S0 = 100
K = 100
T = 1.0
r = 0.03
mu = 0.05
sigma = 0.15
N = 24
M = 50000
dt = T / N
gamma = np.exp(-r * dt)
lam = 0.001
eta = 0.5

# generally we only feed actions and rewards obtained in DP as input to FQI, but we need to pass Q[N] as terminal Q value
# it's going to be used in regression to find weights W that actually recover the Q function
S_dp, X_dp, a_dp, Pi_dp, R_dp, Q_dp, X_min, X_max, Q_N = qlbs_dp(S0=100, K=100, T=1.0, r=0.03, mu=0.05, sigma=0.15, 
        N=24, M=50000, lam=0.001, num_basis=12)


# feed optimal actions and rewards data into the On-Policy FQI agent
#this is us trying to recreate Fig.10.3; note that we feed both optimal actions and optimal rewards 
Q_fqi_on_policy, omega_fqi_on_policy = fqi_off_policy(X_dp, a_dp, R_dp, gamma, X_min, X_max, Q_N)


# compare DP and FQI on-policy option prices <- should be identical!
dp_ask_price = np.mean(-Q_dp[0])
fqi_ask_price_on_policy = np.mean(-Q_fqi_on_policy[0])
print(f"DP Calculated Ask Price:  {dp_ask_price:.4f}")
print(f"FQI Recovered (on-policy) Ask Price:  {fqi_ask_price_on_policy:.4f}")

a_off_policy, R_off_policy, Pi_off_policy = generate_off_policy_data(S_dp, a_dp, K, r, dt, lam, eta)
#print("a_off_policy", a_off_policy)
Q_N = -Pi_off_policy[24] + R_off_policy[24]
#trying to recreate Fig.10.4
#first line evaluates Q*(X, a)
#second line evaluates Q*(x, a*)
Q_fqi_off_policy_hist, omega_fqi_off_policy = fqi_off_policy(X_dp, a_off_policy, R_off_policy, gamma, X_min, X_max, Q_N)
Q_fqi_off_policy_optimal, omega_fqi_off_policy = fqi_off_policy(X_dp, a_dp, R_off_policy, gamma, X_min, X_max, Q_N)

fqi_ask_price_off_policy = np.mean(-Q_fqi_off_policy_hist[0])
print(f"FQI Recovered (off-policy) Ask Price:  {fqi_ask_price_off_policy:.4f}")
plot_QLBS_FQI_actions_Q(a_dp, Q_fqi_off_policy_hist, Q_fqi_off_policy_optimal)


# Calculate Theoretical Black-Scholes Deltas
print("Calculating BS Deltas...")
a_bs = get_bs_deltas(S_dp, K, T, r, sigma, dt)

plot_hedge_comparison(a_bs, a_dp, a_off_policy, num_paths=4)

time_slices = [0, 6, 12, 18, 24] 
    
plot_cross_sectional_hedges(S_dp, a_bs, a_dp, a_off_policy, time_slices)
price_bs = get_bs_prices(S_dp, K, T, r, sigma, dt)
    

price_dp = -Q_dp
price_fqi = -Q_fqi_off_policy_hist 
plot_cross_sectional_prices(S_dp, price_bs, price_dp, price_fqi, time_slices)

# define the hedging frequencies
N_values = [2, 12, 24, 52] 
    
plot_price_vs_hedging_frequency(
    S0, K, T, r, mu, sigma, M, lam, eta, N_values
)