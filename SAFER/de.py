import numpy as np
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.preprocessing import KBinsDiscretizer
from scipy.optimize import minimize_scalar
from tqdm import tqdm

def smooth(y, box_pts=5):
    box = np.ones(box_pts) / box_pts
    y_smooth = np.convolve(y, box, mode='same')
    return y_smooth

def random_histogram_1d(X, s_low=10, s_upper=20):
    """
    Perform random histogram binning on 1D data X and return a density estimation function.
    """
    n_samples = X.shape[0]
    
    # Ensure that n_bins is at least 2
    n_bins = max(2, np.random.randint(s_low, s_upper))
    
    # Use KBinsDiscretizer for uniform-width binning
    discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='uniform')
    X_binned = discretizer.fit_transform(X)

    # Count the frequency of each bin
    bin_counts = np.bincount(X_binned.astype(int).flatten())

    bin_counts_smoothed = smooth(bin_counts, box_pts=15)
    total = bin_counts_smoothed.sum()

    bin_edges = discretizer.bin_edges_[0]  # Note this
    bin_width = bin_edges[1] - bin_edges[0]  # Uniform width, so any adjacent difference gives the bin width

    def density_fn(x):
        x_binned = discretizer.transform(x)
        x_binned = x_binned.astype(int).flatten()
        counts = bin_counts_smoothed[x_binned]

        # Handle out-of-bound values
        counts[x.reshape(-1) < bin_edges[0]] = 1e-8
        counts[x.reshape(-1) > bin_edges[-1]] = 1e-8

        return counts / (total * bin_width)
    
    return density_fn, discretizer

def evaluate_density(f, X):
    """Evaluate the density function f on X"""
    return f(X)

def gbht_fit_1d(X, n_estimators, n_candidates, s_min, s_max):

    n_samples = X.shape[0]
    X = X.reshape(-1, 1) 

    s_hat = np.sqrt(n_samples)
    s_low = s_min + s_hat
    s_upper = s_max + s_hat

    F, _ = random_histogram_1d(X, s_low, s_upper)

    for t in tqdm(range(n_estimators)):
        Ft_x = evaluate_density(F, X)
        Ft_x = np.clip(Ft_x, 1e-10, None)  # Avoid division by zero

        weights = 1.0 / Ft_x  # Weights ω_t,i

        best_score = -np.inf
        best_ft = None

        # 1. Randomly generate multiple candidate histograms
        for k in range(n_candidates):
            ft_k, _ = random_histogram_1d(X, s_low, s_upper)
            ft_k_x = evaluate_density(ft_k, X)
            ft_k_x = np.clip(ft_k_x, 1e-10, None)

            # 2. Compute weighted score
            score = np.sum(weights * ft_k_x)

            # 3. Select the candidate ft with the highest score
            if score > best_score:
                best_score = score
                best_ft = ft_k
                best_ft_x = ft_k_x

        # 4. After selecting best_ft, find the optimal alpha
        def loss(alpha):
            mixture = (1 - alpha) * Ft_x + alpha * best_ft_x
            return -np.sum(np.log(mixture))

        res = minimize_scalar(loss, bounds=(0, 1), method='bounded')
        best_alpha = res.x

        # 5. Update F
        F_prev = F

        def new_density(x, F_prev=F_prev, best_ft=best_ft, best_alpha=best_alpha):
            x = x.reshape(-1, 1)
            return (1 - best_alpha) * evaluate_density(F_prev, x) + best_alpha * evaluate_density(best_ft, x)

        F = new_density

    return F