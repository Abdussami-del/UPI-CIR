import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

class ConstrainedPGDAttack:
    def __init__(self, model, preprocessor, constraints, model_type='sklearn', device='cpu'):
        self.model = model
        self.preprocessor = preprocessor
        self.constraints = constraints
        self.model_type = model_type
        self.device = device

    def _get_model_prediction(self, x_np):
        """Gets prediction from the model. Input is a NumPy array."""
        return self.model.predict_proba(x_np)[:, 1]

    def repair(self, perturbed_df, original_df):
        """Applies all UPI-like constraints to the perturbed data."""
        # This function operates on the unscaled data after inverse transform
        amount_min, amount_max = self.constraints['amount_range']
        perturbed_df['amount'] = np.clip(perturbed_df['amount'], amount_min, amount_max)
        
        daily_limit = self.constraints['daily_limit']
        perturbed_df['amount'] = np.minimum(perturbed_df['amount'], daily_limit)
        
        # Restore immutable features from the original unscaled data
        for col in original_df.columns:
            if col not in ['amount', 'type']: # Assuming only amount and type are mutable
                 perturbed_df[col] = original_df[col]
        return perturbed_df

    def generate(self, X_orig_df, y_orig, eps=0.3, alpha=0.01, steps=40):
        """Generates adversarial examples using a black-box approach."""
        # 1. Start in the processed (scaled) space
        X_proc_orig = self.preprocessor.transform(X_orig_df)
        if hasattr(X_proc_orig, "toarray"):
            X_proc_orig = X_proc_orig.toarray()

        X_proc_adv = X_proc_orig.copy()
        X_proc_adv = X_proc_adv + np.random.uniform(-eps, eps, X_proc_adv.shape)
        
        for _ in tqdm(range(steps), desc="Generating Adversarial Examples"):
            random_grad_sign = np.sign(np.random.randn(*X_proc_adv.shape))
            X_proc_adv = X_proc_adv + alpha * random_grad_sign
            delta = np.clip(X_proc_adv - X_proc_orig, -eps, eps)
            X_proc_adv = X_proc_orig + delta

        # --- Start of Fix ---
        # 2. Manually inverse transform the result back to the original space
        num_transformer = self.preprocessor.named_transformers_['num']
        cat_transformer = self.preprocessor.named_transformers_['cat']
        
        num_feature_count = len(num_transformer.get_feature_names_out())

        # Split the data back into numerical and categorical parts
        X_adv_proc_num = X_proc_adv[:, :num_feature_count]
        X_adv_proc_cat = X_proc_adv[:, num_feature_count:]

        # Inverse transform each part separately
        X_adv_unscaled_num = num_transformer.inverse_transform(X_adv_proc_num)
        X_adv_unscaled_cat = cat_transformer.inverse_transform(X_adv_proc_cat)

        # Get original column names in the correct order
        num_cols = X_orig_df.select_dtypes(include=np.number).columns
        cat_cols = X_orig_df.select_dtypes(exclude=np.number).columns

        # Recreate the unscaled DataFrame
        final_adv_unscaled_df = pd.DataFrame(X_adv_unscaled_num, columns=num_cols, index=X_orig_df.index)
        final_adv_unscaled_df[cat_cols] = X_adv_unscaled_cat
        
        # Ensure original column order
        final_adv_unscaled_df = final_adv_unscaled_df[X_orig_df.columns]
        # --- End of Fix ---
        
        # 3. Apply repair function in the original, unscaled space
        final_repaired_df = self.repair(final_adv_unscaled_df, X_orig_df)

        return final_repaired_df