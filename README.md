<p align="center">
  <h1 align="center">🛡️ A Constraint-Aware Framework for Adversarial Robustness in UPI Fraud Detection</h1>
</p>

<p align="center">
  <a href="https://ieeexplore.ieee.org/document/11308353"><img src="https://img.shields.io/badge/📄_Paper-IEEE_Xplore-00629B.svg" alt="Paper"></a>
  <a href="#"><img src="https://img.shields.io/badge/Python-3.10+-3776AB.svg?logo=python&logoColor=white" alt="Python"></a>
  <a href="#"><img src="https://img.shields.io/badge/TensorFlow-2.16-FF6F00.svg?logo=tensorflow&logoColor=white" alt="TensorFlow"></a>
  <a href="#"><img src="https://img.shields.io/badge/XGBoost-2.0-006600.svg" alt="XGBoost"></a>
  <a href="#"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
</p>

<p align="center">
  <em>A novel domain-constrained adversarial attack and defense framework tailored for India's Unified Payments Interface (UPI) ecosystem, featuring <b>Constrained PGD Attacks</b>, <b>Adversarial Training</b>, and a new <b>UPI-Counterfactual Invariance Regularization (UPI-CIR)</b> defense mechanism.</em>
</p>

---

## 📄 Paper

> **A Constraint-Aware Framework for Adversarial Robustness in UPI Fraud Detection**
>
> 📎 **Read the full paper:** [IEEE Xplore](https://ieeexplore.ieee.org/document/11308353)  |  **DOI:** [10.1109/ICSCN67106.2025.11308353](https://doi.org/10.1109/ICSCN67106.2025.11308353)
>
> 🏛️ **Published at:** *2025 International Conference on Sustainable Communication Networks and Application (ICSCN)*, Theni, India, pp. 701–706
>
> *If you find this work useful, please consider citing it (see [Citation](#-citation) section below).*

---

## 📌 Abstract

Machine learning models for UPI fraud detection are vulnerable to adversarial attacks — carefully crafted perturbations that cause misclassification. However, existing adversarial attack frameworks ignore **real-world domain constraints** inherent in financial transaction systems (e.g., transaction amount limits, daily caps, immutable fields).

This work introduces a **constraint-aware adversarial framework** that:
1. **Generates realistic adversarial attacks** respecting UPI's regulatory and business constraints (Constrained PGD).
2. **Evaluates baseline model vulnerability** under domain-valid adversarial perturbations.
3. **Proposes UPI-CIR** (Counterfactual Invariance Regularization) — a novel defense that trains models to be invariant to legal transaction variations, achieving **27× improvement in F1-Score** under attack compared to standard adversarial training.

---

## 🏗️ Framework Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                         TRAINING PIPELINE                            │
│                                                                      │
│  ┌───────────┐    ┌──────────────────┐    ┌──────────────────────┐   │
│  │ Raw UPI   │───▶│ Feature          │───▶│ Model Training       │   │
│  │ Dataset   │    │ Engineering      │    │ (MLP / XGBoost / LR) │   │
│  └───────────┘    │ • day extraction │    └──────────┬───────────┘   │
│                   │ • hour_of_day    │               │               │
│                   │ • type filtering │               ▼               │
│                   └──────────────────┘    ┌──────────────────────┐   │
│                                          │ Defense Mechanisms    │   │
│                                          │ • Adversarial Train.  │   │
│                                          │ • UPI-CIR (Ours)     │   │
│                                          └──────────┬───────────┘   │
│                                                     │               │
├─────────────────────────────────────────────────────┼───────────────┤
│                      ATTACK PIPELINE                │               │
│                                                     ▼               │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │              Constrained PGD Attack                          │   │
│  │  ┌──────────┐   ┌──────────────┐   ┌─────────────────────┐  │   │
│  │  │ PGD      │──▶│ Inverse      │──▶│ Constraint Repair   │  │   │
│  │  │ in       │   │ Transform to │   │ • amount ∈ [10, 50K]│  │   │
│  │  │ Feature  │   │ Original     │   │ • daily ≤ 1,00,000  │  │   │
│  │  │ Space    │   │ Space        │   │ • immutable fields  │  │   │
│  │  └──────────┘   └──────────────┘   └─────────────────────┘  │   │
│  └──────────────────────────────────────────────────────────────┘   │
│                                                                      │
├──────────────────────────────────────────────────────────────────────┤
│                     EVALUATION PIPELINE                              │
│                                                                      │
│  ┌────────────────┐  ┌──────────────────┐  ┌─────────────────────┐  │
│  │ AUC-ROC / F1   │  │ PR Curve         │  │ SHAP Explainability │  │
│  │ Metrics        │  │ Comparison       │  │ (Clean vs Adv.)     │  │
│  └────────────────┘  └──────────────────┘  └─────────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 🔬 Key Contributions

| #  | Contribution | Description |
|----|-------------|-------------|
| 1  | **Constrained PGD Attack** | A domain-aware adaptation of PGD that operates in scaled feature space and applies a post-hoc repair function to enforce UPI constraints (amount range, daily limits, immutable fields). |
| 2  | **UPI-CIR Defense** | A novel Counterfactual Invariance Regularization method that trains models to produce invariant predictions on legally-equivalent transaction counterfactuals. |
| 3  | **End-to-End Benchmark** | A complete pipeline from data preprocessing to adversarial evaluation with SHAP explainability on a synthetic UPI fraud dataset. |

---

## 📊 Results

### Baseline Model Performance (Clean Data)

| Model                | AUC-ROC  | F1-Score |
|----------------------|----------|----------|
| Logistic Regression  | 0.9785   | 0.0921   |
| XGBoost              | **0.9988** | **0.7093** |
| MLP (Neural Network) | 0.9978   | 0.3185   |

### Impact of Constrained PGD Attack on XGBoost

| Scenario                  | AUC-ROC  | F1-Score | F1 Drop  |
|---------------------------|----------|----------|----------|
| XGBoost (Clean)           | 0.9988   | 0.7093   | —        |
| XGBoost (Under Attack)    | 0.9874   | 0.0439   | **↓ 93.8%** |

> ⚠️ **Key Insight:** Even a domain-constrained attack causes a **93.8% drop in F1-Score** on the best baseline model, demonstrating critical vulnerability in production fraud detectors.

### Defense Mechanism Comparison (MLP Under Attack)

| Defense Strategy              | AUC-ROC  | F1-Score  | Robustness Gain vs Standard |
|-------------------------------|----------|-----------|------------------------------|
| Standard MLP (No Defense)     | 0.9651   | 0.0296    | — (Baseline)                |
| Adversarial Training (AT)     | 0.9490   | 0.0294    | ≈ 0% ❌                     |
| **UPI-CIR (Ours)**           | **0.9901** | **0.8186** | **+2,664% ✅**              |

> 🏆 **UPI-CIR achieves an F1-Score of 0.8186 under attack** — a **27× improvement** over standard adversarial training (0.0294), demonstrating that domain-aware defenses vastly outperform generic adversarial training in constrained financial environments.

### Robust XGBoost (Adversarial Training)

| Model                    | AUC-ROC  | F1-Score |
|--------------------------|----------|----------|
| Robust XGBoost (AT)      | 0.9963   | 0.2054   |

---

## 📈 Visual Results

<p align="center">
  <img src="results/plots/mlp_defense_comparison.png" width="48%" alt="Defense Comparison"/>
  <img src="results/plots/pr_curve_comparison.png" width="48%" alt="PR Curve Comparison"/>
</p>
<p align="center">
  <em>Left: Defense mechanism F1-Score comparison under attack. Right: Precision-Recall curves.</em>
</p>

<p align="center">
  <img src="results/plots/shap_baseline_xgboost.png" width="48%" alt="SHAP Baseline"/>
  <img src="results/plots/shap_comparison_xgboost.png" width="48%" alt="SHAP Comparison"/>
</p>
<p align="center">
  <em>Left: SHAP feature importance on clean data. Right: SHAP comparison (Clean vs Adversarial).</em>
</p>

---

## 🏛️ Project Structure

```
upi-adversarial-robustness/
├── configs/
│   └── experiment_config.yml       # Experiment hyperparameters
├── data/
│   ├── raw/                        # Raw UPI transaction dataset
│   └── processed/                  # Preprocessed artifacts
├── notebooks/
│   └── eda.ipynb                   # Exploratory Data Analysis
├── results/
│   ├── models/                     # Saved trained models (.keras, .json, .joblib)
│   ├── plots/                      # Generated visualizations (SHAP, PR curves, etc.)
│   ├── baseline_metrics.csv        # Clean data evaluation results
│   ├── attack_metrics.csv          # Post-attack evaluation results
│   ├── defense_metrics.csv         # Defense mechanism results
│   └── mlp_defense_comparison.csv  # Head-to-head defense comparison
├── src/
│   ├── main.py                     # End-to-end training & attack pipeline
│   ├── data_preprocessing.py       # Data loading, feature engineering, preprocessing
│   ├── models.py                   # Model architectures (LR, XGBoost, MLP, MLP+CIR)
│   ├── constrained_attack.py       # Constrained PGD attack implementation
│   ├── adversarial_training.py     # Adversarial training defense
│   ├── counterfactuals.py          # Counterfactual generation for UPI-CIR
│   ├── evaluation.py               # Metrics computation & visualization
│   ├── analysis.py                 # SHAP explainability analysis
│   └── validate_results.py         # Result validation & comparison plots
├── requirements.txt
├── Makefile
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/Abdussami-del/UPI-CIR.git
cd upi-adversarial-robustness

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Full Pipeline

```bash
# Run the complete training, attack, and defense pipeline
python -m src.main

# Validate results and generate comparison plots
python -m src.validate_results
```

---

## ⚙️ Configuration

The attack and constraint parameters are defined in `src/main.py`:

| Parameter         | Value          | Description                              |
|-------------------|----------------|------------------------------------------|
| `eps`             | 0.3            | Perturbation budget (ε)                  |
| `alpha`           | 0.01           | PGD step size                            |
| `steps`           | 40             | Number of PGD iterations                 |
| `amount_range`    | [₹10, ₹50,000] | Valid UPI transaction amount range       |
| `daily_limit`     | ₹1,00,000      | Maximum daily transaction limit          |
| `frequency_limit` | 20             | Maximum daily transaction frequency      |
| `lambda_cir`      | 0.5            | CIR regularization weight                |

---

## 🧠 Method Details

### Constrained PGD Attack

Unlike standard PGD attacks, our constrained variant:
1. **Perturbs in scaled feature space** using the trained `StandardScaler`
2. **Inverse transforms** back to original feature space
3. **Applies a repair function** that enforces:
   - Transaction amounts within `[₹10, ₹50,000]`
   - Daily cumulative amount ≤ `₹1,00,000`
   - Immutable fields (sender/receiver IDs, timestamps) remain unchanged

### UPI-CIR (Counterfactual Invariance Regularization)

The UPI-CIR defense introduces a custom training objective:

```
L_total = L_classification(y, ŷ) + λ · L_invariance(ŷ_original, ŷ_counterfactual)
```

Where counterfactuals are generated by applying legal perturbations (±5% amount variation within regulatory bounds) to training transactions. This forces the model to learn fraud patterns that are **invariant to legitimate transaction variations**, making it inherently robust to constrained adversarial attacks.

---

## 📚 Tech Stack

| Component        | Technology                                     |
|------------------|-------------------------------------------------|
| Deep Learning    | TensorFlow / Keras                             |
| Gradient Boosting| XGBoost                                         |
| Classical ML     | Scikit-learn (Logistic Regression, Preprocessing)|
| Explainability   | SHAP                                            |
| Visualization    | Matplotlib, Seaborn                             |
| Data Processing  | Pandas, NumPy                                   |

---

## 📝 Citation

If you use this work in your research, please cite:

```bibtex
@inproceedings{sami2025constraint,
  title={A Constraint-Aware Framework for Adversarial Robustness in UPI Fraud Detection},
  author={Ibrahim, S. P. Siddique and Sivamani, Nukapothula and Sami, Nalbund Abdus and Tejaswi, Kodali and Pbks, Sri Raghupati},
  booktitle={2025 International Conference on Sustainable Communication Networks and Application (ICSCN)},
  pages={701--706},
  year={2025},
  organization={IEEE},
  doi={10.1109/ICSCN67106.2025.11308353}
}
```

---

## 📜 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <b>⭐ If you found this work useful, please consider giving it a star!</b>
</p>
