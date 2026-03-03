import shap
import matplotlib.pyplot as plt
import pandas as pd
import logging

def explain_model(model, X_train, model_type='tree'):
    """Creates a SHAP explainer for a given model."""
    logging.info(f"Creating SHAP {model_type} explainer...")
    if model_type == 'tree':
        return shap.TreeExplainer(model)
    elif model_type == 'linear':
        return shap.LinearExplainer(model, X_train)
    else: 
        background_data = shap.sample(X_train, 100)
        return shap.KernelExplainer(model.predict_proba, background_data)

def plot_shap_summary(explainer, X_data, save_path, max_display=15):
    """Generates and saves a SHAP summary plot."""
    logging.info(f"Generating SHAP summary plot and saving to {save_path}...")
    shap_values = explainer(X_data)
    plt.figure()
    shap.summary_plot(shap_values, X_data, max_display=max_display, show=False)
    plt.title('SHAP Feature Importance (Baseline)', fontsize=16)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_comparative_shap(explainer, X_clean, X_adv, save_path, max_display=15):
    """Generates a side-by-side comparison of SHAP summary plots."""
    logging.info(f"Generating comparative SHAP plot and saving to {save_path}...")
    shap_values_clean = explainer(X_clean)
    shap_values_adv = explainer(X_adv)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle('Comparative SHAP Analysis', fontsize=20)

    plt.sca(axes[0])
    shap.summary_plot(shap_values_clean, X_clean, max_display=max_display, show=False)
    axes[0].set_title('SHAP Importance on Clean Data', fontsize=16)

    plt.sca(axes[1])
    shap.summary_plot(shap_values_adv, X_adv, max_display=max_display, show=False)
    axes[1].set_title('SHAP Importance on Adversarial Data', fontsize=16)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()