from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.utils import class_weight
import numpy as np
import logging
from tqdm import tqdm

# This new import is needed for UPI-CIR
from src.counterfactuals import generate_transaction_counterfactuals

def train_logistic_regression(X_train, y_train):
    """Trains a Logistic Regression model."""
    logging.info("Training Logistic Regression model...")
    model = LogisticRegression(random_state=42, class_weight='balanced', solver='liblinear', max_iter=1000)
    model.fit(X_train, y_train)
    logging.info("Logistic Regression training complete.")
    return model

def train_xgboost(X_train, y_train):
    """Trains an XGBoost model."""
    logging.info("Training XGBoost model...")
    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
    model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss', scale_pos_weight=scale_pos_weight)
    model.fit(X_train, y_train)
    logging.info("XGBoost training complete.")
    return model

def create_mlp_model(input_shape):
    """Creates a simple MLP model architecture."""
    model = Sequential([
        Dense(32, activation='relu', input_shape=(input_shape,)),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    return model

def train_mlp(X_train, y_train, input_shape):
    """Trains a standard Multi-Layer Perceptron model."""
    logging.info("Training standard MLP model...")
    weights = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights = {i: weights[i] for i in range(len(weights))}
    
    model = create_mlp_model(input_shape)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['AUC'])
    
    if hasattr(X_train, "toarray"): X_train = X_train.toarray()
    model.fit(X_train, y_train, epochs=10, batch_size=1024, class_weight=class_weights, verbose=0)
    logging.info("Standard MLP training complete.")
    return model

def train_mlp_with_cir(X_train_orig, y_train, preprocessor, constraints, input_shape, epochs=10, batch_size=1024, lambda_cir=0.5):
    """Trains an MLP with Counterfactual Invariance Regularization (CIR)."""
    logging.info("Training MLP model with UPI-CIR defense...")
    
    model = create_mlp_model(input_shape)
    optimizer = tf.keras.optimizers.Adam()
    bce_loss_fn = tf.keras.losses.BinaryCrossentropy()
    mse_loss_fn = tf.keras.losses.MeanSquaredError()

    # Convert pandas index and series to numpy arrays for TensorFlow dataset
    train_dataset = tf.data.Dataset.from_tensor_slices((X_train_orig.index.to_numpy(), y_train.to_numpy())).shuffle(buffer_size=len(X_train_orig)).batch(batch_size)

    for epoch in range(epochs):
        pbar = tqdm(train_dataset, desc=f"Epoch {epoch + 1}/{epochs}")
        for step, (indices, y_batch) in enumerate(pbar):
            X_batch_orig_df = X_train_orig.loc[indices.numpy()]
            
            # 1. Generate legal counterfactuals
            X_batch_cf_df = generate_transaction_counterfactuals(X_batch_orig_df, constraints)
            
            # 2. Preprocess both original and counterfactual data
            X_batch_orig_proc = preprocessor.transform(X_batch_orig_df)
            X_batch_cf_proc = preprocessor.transform(X_batch_cf_df)
            if hasattr(X_batch_orig_proc, "toarray"): X_batch_orig_proc = X_batch_orig_proc.toarray()
            if hasattr(X_batch_cf_proc, "toarray"): X_batch_cf_proc = X_batch_cf_proc.toarray()

            with tf.GradientTape() as tape:
                # 3. Get predictions for both
                y_pred_orig = model(X_batch_orig_proc, training=True)
                y_pred_cf = model(X_batch_cf_proc, training=True)
                
                # 4. Calculate losses
                classification_loss = bce_loss_fn(y_batch, y_pred_orig)
                invariance_loss = mse_loss_fn(y_pred_orig, y_pred_cf)
                
                # 5. Combine losses
                total_loss = classification_loss + (lambda_cir * invariance_loss)
            
            grads = tape.gradient(total_loss, model.trainable_weights)
            optimizer.apply_gradients(zip(grads, model.trainable_weights))
            pbar.set_postfix({"loss": f"{total_loss.numpy():.4f}", "clf_loss": f"{classification_loss.numpy():.4f}", "inv_loss": f"{invariance_loss.numpy():.4f}"})

    logging.info("MLP with UPI-CIR training complete.")
    return model