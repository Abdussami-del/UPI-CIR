import tensorflow as tf
import joblib
import os
import numpy as np
import pandas as pd
import logging
from src.evaluation import evaluate_model, plot_confusion_matrix, plot_defense_comparison

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def validate():
    logging.info("--- Starting Validation of Saved Results ---")

    # --- File Paths ---
    paths = {
        'mlp': 'results/models/mlp_model.keras',
        'robust_at': 'results/models/robust_mlp_at_model.keras',
        'robust_cir': 'results/models/robust_mlp_cir_model.keras',
        'data': 'results/processed_data.pkl',
        'attacked_baseline': 'results/attacked_baseline_data.pkl',
        'attacked_at': 'results/attacked_at_data.pkl',
        'attacked_cir': 'results/attacked_cir_data.pkl',
        'plots_dir': 'results/plots/',
        'defense_metrics': 'results/defense_metrics.csv'
    }

    # --- 1. Load All Artifacts ---
    logging.info("Loading all data and models...")
    data = joblib.load(paths['data'])
    X_test_proc, y_test = data['X_test_proc'], data['y_test']
    
    X_attacked_baseline = joblib.load(paths['attacked_baseline'])
    X_attacked_at = joblib.load(paths['attacked_at'])
    X_attacked_cir = joblib.load(paths['attacked_cir'])

    mlp_model = tf.keras.models.load_model(paths['mlp'])
    robust_mlp_at = tf.keras.models.load_model(paths['robust_at'])
    robust_mlp_cir = tf.keras.models.load_model(paths['robust_cir'])

    models = {
        "Standard_MLP_Under_Attack": mlp_model,
        "Robust_MLP_(Adv_Training)": robust_mlp_at,
        "Robust_MLP_(UPI-CIR)": robust_mlp_cir
    }
    
    attacked_data = {
        "Standard_MLP_Under_Attack": X_attacked_baseline,
        "Robust_MLP_(Adv_Training)": X_attacked_at,
        "Robust_MLP_(UPI-CIR)": X_attacked_cir
    }

    all_results = []
    
    # --- 2. Evaluate Models Under Attack & Create Confusion Matrices ---
    logging.info("--- Evaluating models under their respective attacks ---")
    for name, model in models.items():
        model.predict_proba = lambda x: np.hstack([1 - model.predict(x, verbose=0), model.predict(x, verbose=0)])
        metrics, y_pred = evaluate_model(model, attacked_data[name], y_test, name)
        all_results.append(metrics)
        plot_confusion_matrix(y_test, y_pred, name, os.path.join(paths['plots_dir'], f"cm_{name.lower()}.png"))

    # --- 3. Evaluate UPI-CIR on Clean Data (Sanity Check) ---
    logging.info("--- Evaluating UPI-CIR model on clean data ---")
    robust_mlp_cir.predict_proba = lambda x: np.hstack([1 - robust_mlp_cir.predict(x, verbose=0), robust_mlp_cir.predict(x, verbose=0)])
    clean_metrics, _ = evaluate_model(robust_mlp_cir, X_test_proc, y_test, "Robust_MLP_(UPI-CIR)_Clean_Data")
    all_results.append(clean_metrics)

    # --- 4. Save Metrics and Create Comparison Plot ---
    pd.DataFrame(all_results).to_csv(paths['defense_metrics'], index=False)
    
    comparison_df = pd.DataFrame([res for res in all_results if "Clean_Data" not in res['model']])
    comp_path = os.path.join(paths['plots_dir'], 'temp_comparison.csv')
    comparison_df.to_csv(comp_path, index=False)
    plot_save_path = os.path.join(paths['plots_dir'], 'defense_comparison.png')
    plot_defense_comparison(comp_path, plot_save_path)
    
    logging.info("--- Validation and plotting complete ---")

if __name__ == '__main__':
    validate()