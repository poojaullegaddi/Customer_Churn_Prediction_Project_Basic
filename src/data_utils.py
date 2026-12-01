import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import DATA_PATH, TARGET, RANDOM_STATE, TEST_SIZE, VALIDATION_SIZE

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")
    if df[TARGET].isna().any():
        raise ValueError("Target column contains missing values.")
    return df

def split_data(df):
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE, stratify=y_train_val
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
