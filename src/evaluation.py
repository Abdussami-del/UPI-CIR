from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve, auc, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import logging

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluates a model and returns a dictionary of metrics."""
    logging.info(f"Evaluating {model_name}...")
    
    if hasattr(X_test, "toarray"):
        X_test_dense = X_test.toarray()
    else:
        X_test_dense = X_test

    y_pred_proba = model.predict_proba(X_test_dense)[:, 1]
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    auc_score = roc_auc_score(y_test, y_pred_proba)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\n--- {model_name} Performance ---")
    print(f"AUC: {auc_score:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(classification_report(y_test, y_pred))
    
    return {'model': model_name, 'auc': auc_score, 'f1_score': f1}

def plot_pr_curves(models, X_test, y_test, model_names, save_path):
    """Plots Precision-Recall curves for a list of models."""
    logging.info(f"Plotting PR curves and saving to {save_path}...")
    plt.figure(figsize=(10, 8))
    sns.set_theme(style="whitegrid")
    
    if hasattr(X_test, "toarray"):
        X_test_dense = X_test.toarray()
    else:
        X_test_dense = X_test
        
    for model, name in zip(models, model_names):
        y_pred_proba = model.predict_proba(X_test_dense)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        pr_auc = auc(recall, precision)
        plt.plot(recall, precision, label=f'{name} (PR-AUC = {pr_auc:.2f})')
        
    plt.title('Precision-Recall Curve Comparison', fontsize=16)
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.legend(loc='best')
    plt.grid(True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_defense_comparison(csv_path, save_path, title='Defense Mechanism Performance Comparison'):
    """Creates a bar chart comparing defense performance."""
    logging.info(f"Plotting defense comparison and saving to {save_path}...")
    
    df = pd.read_csv(csv_path)
    
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    ax = sns.barplot(x='model', y='f1_score', data=df)
    
    ax.set_title(title, fontsize=16)
    ax.set_xlabel('Model Configuration', fontsize=12)
    ax.set_ylabel('F1-Score Under Attack', fontsize=12)
    plt.xticks(rotation=15, ha='right')
    
    for container in ax.containers:
        ax.bar_label(container, fmt='%.4f')
        
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()