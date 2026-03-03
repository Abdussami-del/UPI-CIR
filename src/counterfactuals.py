import pandas as pd
import numpy as np

def generate_transaction_counterfactuals(original_df, constraints):
    """
    Generates plausible counterfactuals for a batch of transactions.
    For this implementation, we'll focus on perturbing the 'amount'.
    """
    cf_df = original_df.copy()
    
    # Get constraints for the amount
    amount_min, amount_max = constraints['amount_range']
    
    # Generate a small random perturbation for the amount
    # Perturbation will be between -5% and +5% of the original amount
    perturbation_factor = np.random.uniform(-0.05, 0.05, size=len(cf_df))
    perturbed_amount = cf_df['amount'] * (1 + perturbation_factor)
    
    # Ensure the new amount is within the legal min/max range
    cf_df['amount'] = np.clip(perturbed_amount, amount_min, amount_max)
    
    return cf_df