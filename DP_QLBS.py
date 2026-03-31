from matplotlib import pyplot as plt
import numpy as np
from scipy.interpolate import BSpline

from scipy.stats import norm


def bs_put_price(S0, K, T, r, sigma):
    
    #Black-Scholes formula for a European Put Option.
    
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    return put_price
def bs_put_delta(S, K, T, r, sigma):
    
    T = np.maximum(T, 1e-10)
    
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    
    # Put delta is simply N(d1) - 1
    put_delta = norm.cdf(d1) - 1.0
    
    return put_delta

def get_bs_deltas(S, K, T, r, sigma, dt):
    
    N, M = S.shape
    #print(", we're using S[1..N] in bs_deltas", N)
    #print("M from S shape is", M)
    bs_deltas = np.zeros((N, M))
    
    for t in range(N):
        time_to_maturity = T - (t * dt)
        bs_deltas[t] = bs_put_delta(S[t], K, time_to_maturity, r, sigma)
        
    return bs_deltas

def get_bs_prices(S, K, T, r, sigma, dt):
    
    N, M = S.shape
    bs_prices = np.zeros((N, M))
    
    for t in range(N):
        
        time_to_maturity = np.maximum(T - (t * dt), 1e-10)
        bs_prices[t] = bs_put_price(S[t], K, time_to_maturity, r, sigma)
        
    return bs_prices


def get_bspline_basis(x_data, X_min, X_max, num_basis=12, degree=3):
        
        # Create knots across the GLOBAL range
        internal_knots = np.linspace(X_min, X_max, num_basis - degree + 1)
        knots = np.concatenate(([X_min]*degree, internal_knots, [X_max]*degree))
        
        Phi = np.zeros((len(x_data), num_basis))
        for i in range(num_basis):
            c = np.zeros(num_basis)
            c[i] = 1.0
            spline = BSpline(knots, c, degree, extrapolate=False)
            Phi[:, i] = np.nan_to_num(spline(x_data))
        return Phi
def plot_qlbs_paths(S, X, a_star, Pi, R, Q, num_paths=10):
    # a random subset of Monte Carlo paths for the QLBS variables.
    #similar to Figure 10.2 from the textbook.
    N = S.shape[0] - 1
    M = S.shape[1]
    
    random_paths = np.random.choice(M, num_paths, replace=False)
    t_steps = np.arange(N + 1)
    
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    fig.subplots_adjust(hspace=0.4, wspace=0.2)
    
    # S_t
    for i in random_paths:
        axes[0, 0].plot(t_steps, S[:, i])
    axes[0, 0].set_title('Simulated stock price $S_t$')
    axes[0, 0].set_xlabel('Time Steps')
    
    # X_t
    for i in random_paths:
        axes[0, 1].plot(t_steps, X[:, i])
    axes[0, 1].set_title('State variable $X_t$')
    axes[0, 1].set_xlabel('Time Steps')
    
    # a*_t
    for i in random_paths:
        axes[1, 0].plot(t_steps, a_star[:, i])
    axes[1, 0].set_title('Optimal action $a^*_t$')
    axes[1, 0].set_xlabel('Time Steps')
    
    # Pi_t
    for i in random_paths:
        axes[1, 1].plot(t_steps, Pi[:, i])
    axes[1, 1].set_title('Optimal portfolio $\Pi_t$')
    axes[1, 1].set_xlabel('Time Steps')
    
    # R_t
    for i in random_paths:
        axes[2, 0].plot(t_steps, R[:, i])
    axes[2, 0].set_title('Rewards $R_t$')
    axes[2, 0].set_xlabel('Time Steps')
    
    # Q*_t
    for i in random_paths:
        axes[2, 1].plot(t_steps, Q[:, i])
    axes[2, 1].set_title('Optimal DP Q-function $Q^*_t$')
    axes[2, 1].set_xlabel('Time Steps')
    
    plt.tight_layout()
    plt.show()

def plot_hedge_comparison(a_bs, a_dp, a_fqi, num_paths=4):
    #plots a side-by-side comparison of Black-Scholes Delta, 
    #DP Optimal Action, and FQI Learned Action for distinct MC paths.
    
    paths = range(num_paths) 
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Hedging Strategy Comparison: BS vs DP vs FQI', fontsize=16)
    
    axes = axes.flatten()
    time_steps = np.arange(a_bs.shape[0] - 1) # Plot up to N-1
    
    for i, path in enumerate(paths):
        if i >= 4: break
        
        # theoretical baseline
        axes[i].plot(time_steps, a_bs[:-1, path], label='BS Delta', 
                     color='green', linewidth=2, alpha=0.7)
        
        # mathematical optimal 
        axes[i].plot(time_steps, a_dp[:-1, path], label='DP Action ($a^*$)', 
                     color='blue', marker='o', markersize=4, alpha=0.8)
        
        # RL learned policy 
        axes[i].plot(time_steps, a_fqi[:-1, path], label='FQI Action', 
                     color='red', linestyle='--', marker='x', markersize=5)
        
        axes[i].set_title(f'Monte Carlo Path {path}')
        axes[i].set_xlabel('Time Step (t)')
        axes[i].set_ylabel('Hedge Position (Shares)')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
        
    plt.tight_layout()
    plt.subplots_adjust(top=0.92) 
    plt.show()
def plot_optimal_price_vs_risk_aversion(S0, K, T, r, mu, sigma, N, M, lambdas_to_test, num_basis=12):
    
    # plots the optimal QLBS option price against different risk aversion levels (lambda),
    #and compares it to the theoretical Black-Scholes baseline.
    
    print("--- Generating Risk Aversion vs. Pricing Plot ---")
    
    
    bs_price = bs_put_price(S0, K, T, r, sigma)
    print(f"Theoretical BS Put Price: {bs_price:.4f}\n")

    qlbs_prices = []

    
    for lam in lambdas_to_test:
        print(f"Running DP for lambda = {lam}...")
        _, _, _, _, _, Q_mat, _, _, _ = qlbs_dp(
            S0=S0, K=K, T=T, r=r, mu=mu, sigma=sigma, 
            N=N, M=M, lam=lam, num_basis=num_basis
        )
        
        ask_price = np.mean(-Q_mat[0])
        qlbs_prices.append(ask_price)
        print(f"-> QLBS Price: {ask_price:.4f}\n")

    fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.scatter(lambdas_to_test, qlbs_prices, color='tab:blue', s=50, label='QLBS Price')
    
    ax.axhline(y=bs_price, color='red', linestyle='-', linewidth=2, label='BS Price')
    
    textstr = f'BS price = {bs_price:.2f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=props)

    ax.set_title("Optimal option price vs risk aversion", fontsize=14)
    ax.set_xlabel("Risk aversion ($\lambda$)", fontsize=12)
    ax.set_ylabel("Optimal option price", fontsize=12)
    
    plt.tight_layout()
    plt.show()

def qlbs_dp(S0, K, T, r, mu, sigma, N, M, lam=0.001, num_basis=12):
    
    #DP Solution: Monte Carlo Implementation for QLBS (Section 10.4.4)
    
    dt = T / N
    gamma = np.exp(-r * dt) 
   
    S = np.zeros((N + 1, M))
    S[0] = S0
    Z = np.random.standard_normal((N, M))
    for t in range(N):
        S[t+1] = S[t] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z[t])
        
    #print(S.shape)
    #print(S)
    print()
    # time-homogeneous state variable X_t
    X = np.log(S) - (mu - 0.5 * sigma**2) * np.arange(N + 1).reshape(-1, 1) * dt
    
    # calculate Global Min and Max across the entire dataset
    X_min, X_max = np.min(X), np.max(X)
    
    Pi = np.zeros((N + 1, M))
    Q = np.zeros((N + 1, M))
    R = np.zeros((N + 1, M))        
    a_star = np.zeros((N + 1, M)) #action at time t=T is zero
    
    # terminal condition at t = T
    Pi[N] = np.maximum(K - S[N], 0) 
    R[N] = -lam * np.var(Pi[N])     
    Q[N] = -Pi[N] - lam *np.var(Pi[N])

    #the textbook says  that R_T = - lam *np.var(Pi[N]), which I did not put here explicitly
    #that - lam *np.var(Pi[N]) is now absorbed into Q_T, which is then used in calculating D: target_Q = R[N-1] + gamma * Q[N]
    # backward Induction
    for t in range(N - 1, -1, -1):
        
        dS = S[t+1] - S[t] * np.exp(r * dt)
        dS_hat = dS - np.mean(dS)
        Pi_hat = Pi[t+1] - np.mean(Pi[t+1]) #should be Pi_hat_t+1
        
        # basis functions evaluated at current states
        Phi = get_bspline_basis(X[t], X_min, X_max, num_basis)
        
        # --- Step A: Optimal Hedge a*_t ---
        # Matrix A (M x M) and Vector B (M x 1)
        A_mat = (Phi.T * (dS_hat**2)) @ Phi

        # OLD: Included the speculative drift term
        #B_vec = Phi.T @ (Pi_hat * dS_hat + (1.0 / (2.0 * gamma * lam)) * dS)
        
        # NEW: Pure risk-based hedge (as per Section 10.4.6), they say they omit the second term in the numerator of Eq.10.45, which translates to second term in B
        B_vec = Phi.T @ (Pi_hat * dS_hat)
        #small lambda affects B, then big B makes bIg phi_t, which makes a_t big (hold +3 options instead of balck-scholes -0.5 for atm put)
        #that big a_t then makes R_t bigger
        #then Q increases, because Q is the expected sum of all future rewards
        #at the end, Pi = -Q, so big Q makes option price Pi smaller, hence why we wee negative option value if lambda is very small
        #lambda acts as speculation dial, when lambda is tiny, the agents ignores option math to become a day trader
        
        
        # Solve for coefficients phi_t using pseudo-inverse
        phi_t = np.linalg.pinv(A_mat) @ B_vec
        
        #reconstruct optimal hedge
        a_star[t] = Phi @ phi_t
        
        Pi[t] = gamma * (Pi[t+1] - a_star[t] * dS)

        # --- Step B: Optimal Q-function Q*_t ---
        R[t] = gamma * a_star[t] * dS - lam * gamma**2 * (
            Pi_hat**2 - 2 * a_star[t] * dS_hat * Pi_hat + (a_star[t]**2) * (dS_hat**2)
        )
        
        # Matrix C (M x M) and Vector D (M x 1)
        C_mat = Phi.T @ Phi
        target_Q = R[t] + gamma * Q[t+1] 
        D_vec = Phi.T @ target_Q
        
        omega_t = np.linalg.pinv(C_mat) @ D_vec
        
        # reconstruct optimal Q-function
        Q[t] = Phi @ omega_t
        
        
        
    print(f"Raw BSM Replication Cost (Pi_0): {np.mean(Pi[0]):.4f}")
    print(f"QLBS Option Ask Price (-Q_0): {np.mean(-Q[0]):.4f}")
    
    return S, X, a_star, Pi, R, Q, X_min, X_max, Q[N]
   



if __name__ == "__main__":
    S0 = 100
    K = 100
    T = 1.0
    r = 0.03
    mu = 0.05
    sigma = 0.15
    N = 24
    M = 50000
    dt = T/N
    bs_price = bs_put_price(S0, K, T, r, sigma)
    print(f"Theoretical BS Put Price: {bs_price:.4f}\n")

    S_mat, X_mat, a_mat, Pi_mat, R_mat, Q_mat, X_min, X_max, Q_N = qlbs_dp(
        S0=100, K=100, T=1.0, r=0.03, mu=0.05, sigma=0.15, 
        N=24, M=50000, lam=0.001, num_basis=12
    )
    #print(a_mat)
    
    plot_qlbs_paths(S_mat, X_mat, a_mat, Pi_mat, R_mat, Q_mat, num_paths=10)


   # define the risk aversion parameters to test
    lambdas_to_test = [0.0001, 0.001, 0.005, 0.010]
    
    
    plot_optimal_price_vs_risk_aversion(
        S0, K, T, r, mu, sigma, N, M, 
        lambdas_to_test=lambdas_to_test, 
        num_basis=12
    )
    