"""
src/preprocessing.py
--------------------
Reusable preprocessing and feature engineering functions
for the Customer Churn Prediction pipeline.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the Telco churn dataset from a CSV or XLS-named-CSV file.
    Handles encoding issues automatically.
    """
    try:
        df = pd.read_csv(filepath)
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, encoding='latin-1')
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix data quality issues:
    - Convert TotalCharges from object to float
    - Fill NaN TotalCharges with 0 (new customers)
    - Drop customerID (non-informative unique key)
    - Encode target: Yes → 1, No → 0
    """
    df = df.copy()

    # TotalCharges contains whitespace strings for brand-new customers
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    # customerID is a unique identifier — no predictive value
    if 'customerID' in df.columns:
        df.drop(columns=['customerID'], inplace=True)

    # Encode binary target
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-driven features:
    - AvgMonthlySpend : total charges / tenure (normalized spend)
    - ChargeRatio     : monthly / total charges (detects recent price changes)
    - TenureBand      : binned lifecycle stage
    - NumServices     : count of add-on services subscribed
    """
    df = df.copy()

    # 1. Average monthly spend normalized by tenure
    df['AvgMonthlySpend'] = np.where(
        df['tenure'] > 0,
        df['TotalCharges'] / df['tenure'],
        df['MonthlyCharges']
    )

    # 2. Ratio of current monthly charge to cumulative total
    df['ChargeRatio'] = np.where(
        df['TotalCharges'] > 0,
        df['MonthlyCharges'] / df['TotalCharges'],
        0
    )

    # 3. Customer lifecycle stage
    df['TenureBand'] = pd.cut(
        df['tenure'],
        bins=[0, 12, 24, 48, 72],
        labels=['0-1yr', '1-2yr', '2-4yr', '4-6yr'],
        include_lowest=True
    ).astype(str)

    # 4. Number of additional services (higher = stronger lock-in)
    service_cols = [
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    df['NumServices'] = df[service_cols].apply(
        lambda row: (row == 'Yes').sum(), axis=1
    )

    return df


def encode_and_scale(X_train: pd.DataFrame,
                     X_test: pd.DataFrame):
    """
    Label-encode categorical columns and StandardScale numeric columns.
    Fits ONLY on X_train to prevent data leakage.

    Returns:
        X_train_scaled, X_test_scaled, feature_names (list)
    """
    X_train = X_train.copy()
    X_test  = X_test.copy()

    cat_features = X_train.select_dtypes(include='object').columns.tolist()
    num_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()

    # Label encode categorical features
    le = LabelEncoder()
    for col in cat_features:
        X_train[col] = le.fit_transform(X_train[col].astype(str))
        X_test[col]  = le.transform(X_test[col].astype(str))

    # Scale numeric features (fit on train only)
    scaler = StandardScaler()
    X_train[num_features] = scaler.fit_transform(X_train[num_features])
    X_test[num_features]  = scaler.transform(X_test[num_features])

    return X_train, X_test, X_train.columns.tolist()