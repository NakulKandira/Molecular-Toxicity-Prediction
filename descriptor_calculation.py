import pandas as pd
from rdkit import Chem
from mordred import Calculator, descriptors
import numpy as np

def calculate_descriptors(df):
    """
    Calculates molecular descriptors for a DataFrame containing SMILES strings.
    """
    print("Calculating molecular descriptors...")
    # Ensure 'mol' column exists for Mordred calculation
    df['mol'] = df['smiles'].apply(lambda x: Chem.MolFromSmiles(x) if x else None)

    # Remove rows where mol conversion failed
    df_valid = df.dropna(subset=['mol'])
    if len(df) != len(df_valid):
        print(f"Warning: {len(df) - len(df_valid)} invalid SMILES strings were discarded.")
    df = df_valid.copy()

    calc = Calculator(descriptors, ignore_3D=True)
    desc_df = calc.pandas(df['mol'])

    # Drop the 'mol' column as it's no longer needed
    df = df.drop(columns=['mol'])

    # Concatenate original DataFrame and descriptors
    df_final = pd.concat([df.reset_index(drop=True), desc_df.reset_index(drop=True)], axis=1)

    print(f"Descriptor calculation complete. Dataset shape: {df_final.shape}")
    return df_final

if __name__ == "__main__":
    # Load the dummy dataset
    try:
        df = pd.read_csv('toxicity_data.csv')
    except FileNotFoundError:
        print("Error: 'toxicity_data.csv' not found. Please run 'data_preparation.py' first.")
        exit()

    # Calculate descriptors
    df_with_descriptors = calculate_descriptors(df)

    # Save the DataFrame with descriptors
    df_with_descriptors.to_csv('toxicity_data_with_descriptors.csv', index=False)
    print("Dataset with descriptors saved to 'toxicity_data_with_descriptors.csv'")
