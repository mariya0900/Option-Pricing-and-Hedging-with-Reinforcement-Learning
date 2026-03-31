import matplotlib.pyplot as plt
import numpy as np





def plot_QLBS_FQI_actions_Q(a_star, Q_a, Q_a_star, num_paths=10):
    """
    Plots a random subset of Monte Carlo paths for the QLBS variables.
    Replicates Figure 10.2 from the textbook.
    """
    N = Q_a_star.shape[0] - 1
    time_steps = np.arange(N + 1)
    
    # Select two distinct batches of paths to represent "two MC batches"
    batch1 = range(0, num_paths)
    batch2 = range(num_paths, 2 * num_paths)
    
    fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(12, 12))
    
    # ---------------------------------------------------------
    # ROW 1: Optimal action a_t^*
    # ---------------------------------------------------------
    axes[0, 0].plot(time_steps, a_star[:, batch1]) 
    axes[0, 0].set_title('Optimal action $a_t^*$')
    
    axes[0, 1].plot(time_steps, a_star[:, batch2])
    axes[0, 1].set_title('Optimal action $a_t^*$')
    
    
    # ---------------------------------------------------------
    # ROW 2: Q-function Q_t^*(X_t, a_t)  [Historical Evaluation]
    # ---------------------------------------------------------
    axes[1, 0].plot(time_steps, Q_a[:, batch1])
    axes[1, 0].set_title('Q-function $Q_t^*(X_t, a_t)$')
    
    axes[1, 1].plot(time_steps, Q_a[:, batch2])
    axes[1, 1].set_title('Q-function $Q_t^*(X_t, a_t)$')
    
    
    # ---------------------------------------------------------
    # ROW 3: Optimal Q-function Q_t^*(X_t, a_t^*)
    # ---------------------------------------------------------
    axes[2, 0].plot(time_steps, Q_a_star[:, batch1])
    axes[2, 0].set_title('Optimal Q-function $Q_t^*(X_t, a_t^*)$')
    axes[2, 0].set_xlabel('Time Steps')
    
    axes[2, 1].plot(time_steps, Q_a_star[:, batch2])
    axes[2, 1].set_title('Optimal Q-function $Q_t^*(X_t, a_t^*)$')
    axes[2, 1].set_xlabel('Time Steps')
    
    plt.tight_layout()
    plt.show()



def plot_hedge_comparison(a_bs, a_dp, a_fqi, num_paths=4):
    
    paths = range(num_paths) 
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Hedging Strategy Comparison: BS vs DP vs FQI', fontsize=16)
    
    axes = axes.flatten()
    time_steps = np.arange(a_bs.shape[0] - 1) # Plot up to N-1
    
    for i, path in enumerate(paths):
        if i >= 4: break
        
        axes[i].plot(time_steps, a_bs[:-1, path], label='BS Delta', 
                     color='green', linewidth=2, alpha=0.7)
        
        axes[i].plot(time_steps, a_dp[:-1, path], label='DP Action ($a^*$)', 
                     color='blue', marker='o', markersize=4, alpha=0.8)
        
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

def plot_cross_sectional_hedges(S, a_bs, a_dp, a_fqi, time_slices):
    
    fig, axes = plt.subplots(nrows=6, ncols=1, figsize=(10, 24))
    fig.suptitle('Hedge Position vs. Stock Price', fontsize=16)

    for i, t in enumerate(time_slices):
        if i >= len(axes): break
        
        # sort the stock prices to plot a smooth, continuous Black-Scholes line
        sort_idx = np.argsort(S[t])
        S_sorted = S[t, sort_idx]
        a_bs_sorted = a_bs[t, sort_idx]

        axes[i].scatter(S[t], a_fqi[t], color='yellow', alpha=0.3, s=15, label='FQI Action', marker='o')
        axes[i].scatter(S[t], a_dp[t], color='blue', alpha=0.3, s=15, label='DP Action', marker='x')
        axes[i].plot(S_sorted, a_bs_sorted, color='green', linewidth=3, label='BS Delta')

        axes[i].set_title(f'Time Step t = {t} (T = {t/24:.2f})')
        axes[i].set_xlabel('Stock Price ($S_t$)')
        axes[i].set_ylabel('Hedge Position ($\Delta$)')
        
        axes[i].set_ylim([-1.1, 0.1])
        axes[i].grid(True, alpha=0.3)
        axes[i].legend()

    plt.tight_layout()
    plt.subplots_adjust(top=0.92) 
    plt.show()
import numpy as np

def plot_cross_sectional_hedges(S, a_bs, a_dp, a_fqi, time_slices):
    #hedge position vs stock prices at specific timesteps
    fig, axes = plt.subplots(nrows=5, ncols=1, figsize=(10, 24))
    
    for i, t in enumerate(time_slices):
        if i >= len(axes): break
        ax = axes[i]
        
        # sort the stock prices to plot a smooth, continuous Black-Scholes line
        sort_idx = np.argsort(S[t])
        S_sorted = S[t, sort_idx]
        a_bs_sorted = a_bs[t, sort_idx]

        ax.scatter(S[t], a_fqi[t], color='gray', alpha=0.1, s=15, label='FQI Action', marker='o')
        
        ax.scatter(S[t], a_dp[t], color='blue', alpha=0.9, s=15, label='DP Action', marker='x')
        
        ax.plot(S_sorted, a_bs_sorted, color='green', linewidth=3, label='BS Delta')

        maturity_fraction = t / (S.shape[0] - 1)
        ax.set_title(f'Time Step t = {t} (T = {maturity_fraction:.2f})')
        
        ax.set_ylabel('Hedge Position ($\Delta$)')
        
        if t == 0:
            ax.set_xlim([S[0,0] * 0.95, S[0,0] * 1.05])

        if i == len(time_slices) - 1:
            ax.set_xlabel('Stock Price ($S_t$)') 

        ax.set_ylim([-1.1, 0.1])
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.subplots_adjust(top=0.95, bottom=0.05, hspace=0.4)
    plt.show()



def plot_cross_sectional_prices(S, price_bs, price_dp, price_fqi, time_slices):
    
    fig, axes = plt.subplots(nrows=5, ncols=1, figsize=(10, 24))
    
    for i, t in enumerate(time_slices):
        if i >= len(axes): break
        ax = axes[i]
        
        sort_idx = np.argsort(S[t])
        S_sorted = S[t, sort_idx]
        price_bs_sorted = price_bs[t, sort_idx]

        ax.scatter(S[t], price_fqi[t], color='red', alpha=0.6, s=15, label='FQI Price', marker='o')
        ax.scatter(S[t], price_dp[t], color='blue', alpha=0.6, s=15, label='DP Price', marker='x')
        ax.plot(S_sorted, price_bs_sorted, color='green', linewidth=3, label='BS Price')

        maturity_fraction = t / (S.shape[0] - 1)
        ax.set_title(f'Time Step t = {t} (T = {maturity_fraction:.2f})')

        if i == len(time_slices) - 1:
            ax.set_xlabel('Stock Price ($S_t$)')
        ax.set_ylabel('Put Option Price')
        
        if t == 0:
            ax.set_xlim([S[0,0] * 0.95, S[0,0] * 1.05])
            
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.subplots_adjust(top=0.95, bottom=0.05, hspace=0.4)
    plt.show()