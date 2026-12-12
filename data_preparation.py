import pandas as pd
from rdkit import Chem

def load_split_data(train_file='train.csv', valid_file='valid.csv', test_file='test.csv'):
    """
    Loads pre-split real-world toxicity datasets (train, validation, test).

    Args:
        train_file (str): Path to the training CSV file.
        valid_file (str): Path to the validation CSV file.
        test_file (str): Path to the test CSV file.

    Returns:
        tuple: (train_df, valid_df, test_df) as pandas DataFrames.
    """
    print("Loading pre-split real-world data...")

    try:
        train_df = pd.read_csv(train_file)
        valid_df = pd.read_csv(valid_file)
        test_df = pd.read_csv(test_file)
    except FileNotFoundError as e:
        print(f"Error: One or more data files not found: {e}")
        print("Please ensure 'train.csv', 'valid.csv', and 'test.csv' are in your project directory.")
        print("These files should contain 'smiles' and 'label' columns.")
        # Exit or raise error if critical files are missing
        raise FileNotFoundError("Missing required data files. Cannot proceed without train.csv, valid.csv, and test.csv.")
    except Exception as e:
        print(f"An error occurred while loading data: {e}")
        raise

    # Basic validation of columns
    for df_name, df in zip(['train', 'valid', 'test'], [train_df, valid_df, test_df]):
        if 'smiles' not in df.columns or 'label' not in df.columns:
            raise ValueError(f"'{df_name}.csv' must contain 'smiles' and 'label' columns.")
        df['label'] = df['label'].astype(int) # Ensure labels are integers

        # Optional: Check for invalid SMILES and remove
        initial_len = len(df)
        df['mol'] = df['smiles'].apply(lambda x: Chem.MolFromSmiles(x) if x else None)
        df_valid = df.dropna(subset=['mol'])
        if len(df_valid) < initial_len:
            print(f"Warning: {initial_len - len(df_valid)} invalid SMILES removed from {df_name} set.")
        df = df_valid.drop(columns=['mol']) # Drop the 'mol' column

        print(f"{df_name.capitalize()} set loaded with {len(df)} samples.")
        print(f"{df_name.capitalize()} label distribution:\n{df['label'].value_counts()}")

    return train_df, valid_df, test_df

if __name__ == "__main__":
    # This block will run if you execute data_preparation.py directly
    # It will attempt to load your CSVs and print their basic info
    try:
        train_df, valid_df, test_df = load_split_data()
        print("\nData loading and initial preparation complete.")
    except Exception as e:
        print(f"Failed to load data: {e}")

