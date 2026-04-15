from scipy.stats import gaussian_kde
import numpy as np
from SAFER.de import gbht_fit_1d


def estimate_alt_proportion(alt_scores, mix_scores, lambda_):   

        
    def G(x):
        return x

    num_p_value_greater_than_lambda = 0
    # Here, the new_q is the score of the new test sample and could be further processed to ensure clean samples tend to have higher scores
    for new_q in mix_scores:
        new_p_value = (1 + np.sum(G(alt_scores) <= G(new_q))) / (1 + len(alt_scores))
        if new_p_value > lambda_:
            num_p_value_greater_than_lambda += 1

    return num_p_value_greater_than_lambda / (len(mix_scores) * (1 - lambda_))
class SAFER:
    def __init__(self, alt_scores, mix_scores, alpha, lambd, bandwidth_kde, de_kwargs):

        # bandwidth_kde can be a scalar or a string indicating the method for bandwidth selection
        if de_kwargs['name'] == 'kde':
            self.alt_scores = alt_scores
            self.mix_scores = mix_scores
            self.alt_pdf = gaussian_kde(alt_scores, bandwidth_kde)
            self.mix_pdf = gaussian_kde(mix_scores, bandwidth_kde)
        elif de_kwargs['name'] == 'gbht':
            self.alt_scores = alt_scores.reshape(-1, 1)
            self.mix_scores = mix_scores.reshape(-1, 1)
            self.alt_pdf = gbht_fit_1d(self.alt_scores, **de_kwargs['gbht_kwargs'])
            self.mix_pdf = gbht_fit_1d(self.mix_scores, **de_kwargs['gbht_kwargs'])
        else:   
            raise ValueError("Unsupported density estimation method.")

        self.alt_proportion = estimate_alt_proportion(alt_scores=self.alt_scores, mix_scores=self.mix_scores, lambda_=lambd)

        self.alpha = alpha

    def compute_local_fdr(self):
        # new_test_score should be a scalar

        pd_on_alt = self.alt_pdf(self.mix_scores)
        # model the P(w|Y=1)
        pd_on_mix = self.mix_pdf(self.mix_scores)
        # model the P(w)

        alt_proportion = self.alt_proportion
        # model the P(Y=1). This is the "clean sample" is the sample we are interested in selecting, so it is treated as the alternative hypothesis here.

        local_fdr_inv = alt_proportion * pd_on_alt / pd_on_mix

        local_fdr_inv = np.clip(local_fdr_inv, 0, 1)

        return 1 - local_fdr_inv


    def make_decisions(self):

        local_fdr_inv = self.compute_local_fdr()

        n = len(local_fdr_inv)
        idx_sorted = np.argsort(local_fdr_inv)  # Sort L_j in ascending order
        L_sorted = local_fdr_inv[idx_sorted]

        cum_L = np.cumsum(L_sorted)
        cum_R = np.arange(1, n + 1)

        # Compute V/R for each prefix
        far = cum_L / cum_R 

        # Find the largest k such that far[k] <= alpha
        k = np.where(far <= self.alpha)[0]
        if len(k) == 0:
            return np.zeros(n, dtype=int)  # No samples satisfy the constraint
        k_max = k[-1] + 1  # +1 because k[-1] is the last index satisfying the constraint

        print("The estimated far: ", far[k[-1]])

        # Construct delta
        decisions = np.zeros(n, dtype=int)
        decisions[idx_sorted[:k_max]] = 1

        return decisions
    