import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np
import joblib

def preprocess_data(train_df, valid_df, test_df, random_state=42):
    """
    Preprocesses the train, validation, and test datasets:
    - Removes descriptors with missing values (common across all sets).
    - Normalizes features using StandardScaler (fitted on training data only).
    """
    print("Starting data preprocessing for train, validation, and test sets...")

    # Separate features (X) and target (y) for all sets
    X_train = train_df.drop(columns=['smiles', 'label'], errors='ignore')
    y_train = train_df['label']
    X_valid = valid_df.drop(columns=['smiles', 'label'], errors='ignore')
    y_valid = valid_df['label']
    X_test = test_df.drop(columns=['smiles', 'label'], errors='ignore')
    y_test = test_df['label']

    # Convert all descriptor columns to numeric, coercing errors
    for df_set in [X_train, X_valid, X_test]:
        for col in df_set.columns:
            df_set[col] = pd.to_numeric(df_set[col], errors='coerce')

    # Identify columns with missing values (NaNs) across the training set
    # We will drop these columns from all sets to maintain consistency
    cols_to_drop_train = X_train.columns[X_train.isnull().any()].tolist()
    # Also identify columns that are all NaN in any set after conversion
    cols_all_nan_train = X_train.columns[X_train.isnull().all()].tolist()
    cols_all_nan_valid = X_valid.columns[X_valid.isnull().all()].tolist()
    cols_all_nan_test = X_test.columns[X_test.isnull().all()].tolist()

    all_cols_to_drop = list(set(cols_to_drop_train + cols_all_nan_train + cols_all_nan_valid + cols_all_nan_test))

    initial_train_cols = X_train.shape[1]
    X_train = X_train.drop(columns=all_cols_to_drop, errors='ignore')
    X_valid = X_valid.drop(columns=all_cols_to_drop, errors='ignore')
    X_test = X_test.drop(columns=all_cols_to_drop, errors='ignore')
    print(f"Removed {initial_train_cols - X_train.shape[1]} common columns with missing values across sets.")

    # Drop rows with any remaining NaNs (should be few after column drop, but good safeguard)
    # Ensure y aligns with X after dropping rows
    initial_train_rows = X_train.shape[0]
    X_train = X_train.dropna(axis=0, how='any')
    y_train = y_train[X_train.index]
    print(f"Removed {initial_train_rows - X_train.shape[0]} rows with missing values from train set.")

    initial_valid_rows = X_valid.shape[0]
    X_valid = X_valid.dropna(axis=0, how='any')
    y_valid = y_valid[X_valid.index]
    print(f"Removed {initial_valid_rows - X_valid.shape[0]} rows with missing values from valid set.")

    initial_test_rows = X_test.shape[0]
    X_test = X_test.dropna(axis=0, how='any')
    y_test = y_test[X_test.index]
    print(f"Removed {initial_test_rows - X_test.shape[0]} rows with missing values from test set.")

    if X_train.empty or X_valid.empty or X_test.empty:
        raise ValueError("One or more datasets became empty after cleaning. Check your data and descriptor calculation.")

    # Ensure all sets have the exact same columns after cleaning
    common_cols = list(set(X_train.columns) & set(X_valid.columns) & set(X_test.columns))
    X_train = X_train[common_cols]
    X_valid = X_valid[common_cols]
    X_test = X_test[common_cols]

    # Store the names of the columns that were kept after cleaning
    kept_descriptor_columns = common_cols

    # Normalize features using StandardScaler (fit only on training data)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_valid_scaled = scaler.transform(X_valid) # Transform validation set
    X_test_scaled = scaler.transform(X_test)   # Transform test set

    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    X_valid_scaled_df = pd.DataFrame(X_valid_scaled, columns=X_valid.columns, index=X_valid.index)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)


    print(f"Data preprocessing complete. Train shape: {X_train_scaled_df.shape}, Valid shape: {X_valid_scaled_df.shape}, Test shape: {X_test_scaled_df.shape}")
    return X_train_scaled_df, X_valid_scaled_df, X_test_scaled_df, y_train, y_valid, y_test, scaler, kept_descriptor_columns

if __name__ == "__main__":
    # This block will run if you execute preprocessing.py directly
    # It assumes you have toxicity_data_with_descriptors.csv, so it will split it
    # For this project, main.py orchestrates the loading and preprocessing.
    print("This script is usually run via main.py for full workflow orchestration.")
    print("Ensure you have 'toxicity_data_with_descriptors.csv' if running standalone.")
    try:
        # Dummy load for standalone test (replace with actual split data if needed)
        df_full = pd.read_csv('toxicity_data_with_descriptors.csv')
        # Simulate a split for standalone test
        from sklearn.model_selection import train_test_split
        train_df, temp_df = train_test_split(df_full, test_size=0.4, random_state=42)
        valid_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

        X_train, X_valid, X_test, y_train, y_valid, y_test, scaler, kept_descriptor_columns = preprocess_data(train_df, valid_df, test_df)

        X_train.to_csv('X_train_processed.csv', index=False)
        X_valid.to_csv('X_valid_processed.csv', index=False)
        X_test.to_csv('X_test_processed.csv', index=False)
        y_train.to_csv('y_train_processed.csv', index=False)
        y_valid.to_csv('y_valid_processed.csv', index=False)
        y_test.to_csv('y_test_processed.csv', index=False)
        joblib.dump(scaler, 'scaler.pkl')
        joblib.dump(kept_descriptor_columns, 'descriptor_columns.pkl')
        print("Preprocessed data, scaler, and descriptor column names saved for standalone test.")

    except FileNotFoundError:
        print("Error: 'toxicity_data_with_descriptors.csv' not found. Run data_preparation.py and descriptor_calculation.py first.")
    except Exception as e:
        print(f"An error occurred during standalone preprocessing: {e}")
