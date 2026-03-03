import pandas as pd
import joblib
import os
import numpy as np
import logging

from src.data_preprocessing import load_data, feature_engineering, preprocess_data
from src.models import train_mlp, train_mlp_with_cir
from src.evaluation import evaluate_model
from src.constrained_attack import ConstrainedPGDAttack
from src.adversarial_training import perform_adversarial_training

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    config = {
        'data': {'raw_path': 'data/raw/upi_dataset.csv', 'processed_path': 'results/processed_data.pkl'},
        'models': {
            'mlp_path': 'results/models/mlp_model.keras',
            'robust_mlp_at_path': 'results/models/robust_mlp_at_model.keras',
            'robust_mlp_cir_path': 'results/models/robust_mlp_cir_model.keras'
        },
        'results': {'plots_dir': 'results/plots/'},
        'attack_params': {'eps': 0.3, 'alpha': 0.01, 'steps': 40},
        'constraints': {'amount_range': [10.0, 50000.0], 'daily_limit': 100000.0, 'frequency_limit': 20},
        'artifacts': {
            'attacked_baseline_path': 'results/attacked_baseline_data.pkl',
            'attacked_at_path': 'results/attacked_at_data.pkl',
            'attacked_cir_path': 'results/attacked_cir_data.pkl'
        }
    }

    logging.info("Setting up directories...")
    os.makedirs(config['results']['plots_dir'], exist_ok=True)
    os.makedirs(os.path.dirname(config['models']['mlp_path']), exist_ok=True)

    logging.info("--- 1. Data Processing ---")
    df = load_data(config['data']['raw_path'])
    df = feature_engineering(df)
    X_train_proc, X_test_proc, y_train, y_test, preprocessor, X_train_orig, X_test_orig = preprocess_data(df)
    joblib.dump({'X_test_proc': X_test_proc, 'y_test': y_test}, config['data']['processed_path'])

    logging.info("--- 2. Baseline MLP Model Training ---")
    mlp_model = train_mlp(X_train_proc, y_train, input_shape=X_train_proc.shape[1])
    mlp_model.save(config['models']['mlp_path'])
    mlp_model.predict_proba = lambda x: np.hstack([1 - mlp_model.predict(x, verbose=0), mlp_model.predict(x, verbose=0)])

    logging.info("--- 3. Generating Adversarial Data for Baseline MLP ---")
    if hasattr(X_test_proc, 'toarray'): X_test_proc_dense = X_test_proc.toarray()
    else: X_test_proc_dense = X_test_proc
    y_pred_mlp = (mlp_model.predict_proba(X_test_proc_dense)[:, 1] > 0.5).astype(int)
    mask = (y_pred_mlp == y_test) & (y_test == 0)
    X_test_to_attack = X_test_orig[mask]
    y_target = pd.Series(np.ones(len(X_test_to_attack)), index=X_test_to_attack.index)
    
    attack_on_baseline = ConstrainedPGDAttack(model=mlp_model, preprocessor=preprocessor, constraints=config['constraints'], model_type='tf')
    X_adv_baseline_df = attack_on_baseline.generate(X_orig_df=X_test_to_attack, y_orig=y_target, **config['attack_params'])
    X_adv_baseline_proc = preprocessor.transform(X_adv_baseline_df)
    X_test_under_attack_proc = X_test_proc.copy()
    X_test_under_attack_proc[mask] = X_adv_baseline_proc
    joblib.dump(X_test_under_attack_proc, config['artifacts']['attacked_baseline_path'])
    
    logging.info("--- 4. Training Defenses ---")
    robust_mlp_at = perform_adversarial_training(model=mlp_model, preprocessor=preprocessor, X_train_orig=X_train_orig, y_train=y_train, constraints=config['constraints'], model_type='mlp')
    robust_mlp_at.save(config['models']['robust_mlp_at_path'])
    
    robust_mlp_cir = train_mlp_with_cir(X_train_orig=X_train_orig, y_train=y_train, preprocessor=preprocessor, constraints=config['constraints'], input_shape=X_train_proc.shape[1])
    robust_mlp_cir.save(config['models']['robust_mlp_cir_path'])

    logging.info("--- 5. Generating Adversarial Data for Defended Models ---")
    robust_mlp_at.predict_proba = lambda x: np.hstack([1 - robust_mlp_at.predict(x, verbose=0), robust_mlp_at.predict(x, verbose=0)])
    attack_on_at = ConstrainedPGDAttack(model=robust_mlp_at, preprocessor=preprocessor, constraints=config['constraints'], model_type='tf')
    X_adv_at_df = attack_on_at.generate(X_orig_df=X_test_to_attack, y_orig=y_target, **config['attack_params'])
    X_adv_at_proc = preprocessor.transform(X_adv_at_df)
    X_test_at_under_attack_proc = X_test_proc.copy()
    X_test_at_under_attack_proc[mask] = X_adv_at_proc
    joblib.dump(X_test_at_under_attack_proc, config['artifacts']['attacked_at_path'])
    
    robust_mlp_cir.predict_proba = lambda x: np.hstack([1 - robust_mlp_cir.predict(x, verbose=0), robust_mlp_cir.predict(x, verbose=0)])
    attack_on_cir = ConstrainedPGDAttack(model=robust_mlp_cir, preprocessor=preprocessor, constraints=config['constraints'], model_type='tf')
    X_adv_cir_df = attack_on_cir.generate(X_orig_df=X_test_to_attack, y_orig=y_target, **config['attack_params'])
    X_adv_cir_proc = preprocessor.transform(X_adv_cir_df)
    X_test_cir_under_attack_proc = X_test_proc.copy()
    X_test_cir_under_attack_proc[mask] = X_adv_cir_proc
    joblib.dump(X_test_cir_under_attack_proc, config['artifacts']['attacked_cir_path'])

    logging.info("Main script finished generating all models and data artifacts.")

if __name__ == '__main__':
    main()