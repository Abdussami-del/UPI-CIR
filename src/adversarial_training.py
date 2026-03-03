import numpy as np
import pandas as pd
from src.constrained_attack import ConstrainedPGDAttack
from src.models import train_logistic_regression, train_xgboost, train_mlp
import logging

def perform_adversarial_training(model, preprocessor, X_train_orig, y_train,
                                 constraints, model_type):
    """Performs adversarial training for a given model."""
    logging.info(f"Starting adversarial training for {model_type} model...")
    
    # --- Start of Fix ---
    # The call to ConstrainedPGDAttack is now simpler and matches the new version.
    attack_model_type = 'tf' if model_type == 'mlp' else 'sklearn'
    attack = ConstrainedPGDAttack(
        model=model,
        preprocessor=preprocessor,
        constraints=constraints,
        model_type=attack_model_type
    )
    # --- End of Fix ---
    
    sample_size = min(5000, len(X_train_orig))
    X_train_sample = X_train_orig.sample(n=sample_size, random_state=42)
    y_train_sample = y_train.loc[X_train_sample.index]
    
    # Target label for the attack is '1' (fraud)
    y_target_for_attack = pd.Series(np.ones_like(y_train_sample), index=y_train_sample.index)
    
    X_adv_train_df = attack.generate(X_train_sample, y_target_for_attack, eps=0.1, steps=20)
    y_adv_train = y_train_sample # The labels for the adversarial examples are their original, correct labels
    
    # Augment the original training data
    X_train_augmented = pd.concat([X_train_orig, X_adv_train_df])
    y_train_augmented = pd.concat([y_train, y_adv_train])
    
    # Preprocess the now-augmented training data
    X_train_aug_processed = preprocessor.transform(X_train_augmented)
    
    logging.info(f"Retraining {model_type} model on augmented data...")
    robust_model = None
    if model_type == 'logistic_regression':
        robust_model = train_logistic_regression(X_train_aug_processed, y_train_augmented)
    elif model_type == 'xgboost':
        robust_model = train_xgboost(X_train_aug_processed, y_train_augmented)
    elif model_type == 'mlp':
        input_shape = X_train_aug_processed.shape[1]
        robust_model = train_mlp(X_train_aug_processed, y_train_augmented, input_shape)
    
    logging.info(f"Adversarial training for {model_type} complete.")
    return robust_model