import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(filepath):
    """Loads the dataset from a CSV file."""
    logging.info(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    return df

def feature_engineering(df):
    """Creates new features."""
    logging.info("Performing feature engineering...")
    df['day'] = df['step'] // 24
    df['hour_of_day'] = df['step'] % 24
    df = df[df['type'].isin(['TRANSFER', 'CASH_OUT'])].copy()
    df['isFraud'] = np.where(df['isFraud'] == 1, 1, 0)
    return df

def preprocess_data(df):
    """Prepares the data for modeling."""
    logging.info("Preprocessing data...")
    # Drop columns not useful for modeling
    X = df.drop(columns=['isFraud', 'step', 'nameOrig', 'nameDest', 'isFlaggedFraud'])
    y = df['isFraud']
    
    categorical_features = ['type']
    numerical_features = X.select_dtypes(include=np.number).columns.tolist()

    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_train_orig = X_train.copy()
    X_test_orig = X_test.copy()
    
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    logging.info("Data preprocessing complete.")
    
    return (X_train_processed, X_test_processed, y_train, y_test, 
            preprocessor, X_train_orig, X_test_orig)