import torch
import pandas as pd
from rdkit import Chem
from mordred import Calculator, descriptors
from sklearn.preprocessing import StandardScaler
import joblib # For loading the scaler, column names, and hyperparameters
from model import ToxicityNN # Import the MLP model definition
import numpy as np

def predict_toxicity(smiles_list, model_type, model_path, scaler, descriptor_columns, mlp_hyperparams=None):
    """
    Predicts toxicity for a list of SMILES strings using a specified model.

    Args:
        smiles_list (list): List of SMILES strings to predict.
        model_type (str): Type of model to use ('mlp', 'xgboost', 'random_forest', 'svc', 'logistic_regression').
        model_path (str): Path to the saved model file.
        scaler (StandardScaler): Fitted StandardScaler object.
        descriptor_columns (list): List of column names used for descriptors during training.
        mlp_hyperparams (dict, optional): Dictionary of MLP hyperparameters if model_type is 'mlp'.

    Returns:
        pandas.DataFrame: DataFrame with SMILES, toxicity probability, and prediction.
    """
    print(f"Starting toxicity prediction for new SMILES using {model_type} model...")

    # 1. Create a DataFrame from the SMILES list
    df_new = pd.DataFrame({'smiles': smiles_list})

    # 2. Calculate descriptors for new SMILES
    df_new['mol'] = df_new['smiles'].apply(lambda x: Chem.MolFromSmiles(x) if x else None)
    df_valid_smiles = df_new.dropna(subset=['mol'])
    if len(df_new) != len(df_valid_smiles):
        print(f"Warning: {len(df_new) - len(df_valid_smiles)} invalid SMILES strings were discarded for prediction.")

    if df_valid_smiles.empty:
        print("No valid SMILES provided for prediction.")
        return pd.DataFrame(columns=['smiles', 'toxicity_probability', 'prediction'])

    calc = Calculator(descriptors, ignore_3D=True)
    desc_df_new = calc.pandas(df_valid_smiles['mol'])

    # Convert all descriptor columns to numeric, coercing errors
    for col in desc_df_new.columns:
        desc_df_new[col] = pd.to_numeric(desc_df_new[col], errors='coerce')

    # Ensure the new descriptors have the same columns as the training data
    X_new_processed = pd.DataFrame(columns=descriptor_columns)
    for col in descriptor_columns:
        if col in desc_df_new.columns:
            X_new_processed[col] = desc_df_new[col]
        else:
            X_new_processed[col] = 0 # Fill missing columns with 0

    X_new_processed = X_new_processed[descriptor_columns]
    X_new_processed = X_new_processed.fillna(0) # Fill any remaining NaNs

    # 3. Scale the new descriptors using the *trained* scaler
    X_new_scaled = scaler.transform(X_new_processed)

    # 4. Load model and make predictions
    model = None
    if model_type == 'mlp':
        if mlp_hyperparams is None:
            raise ValueError("MLP model requires mlp_hyperparams for initialization.")
        input_dim = len(descriptor_columns)
        model = ToxicityNN(
            input_dim,
            hidden_dim1=mlp_hyperparams['hidden_dim1'],
            hidden_dim2=mlp_hyperparams['hidden_dim2'],
            dropout_rate=mlp_hyperparams['dropout_rate']
        )
        model.load_state_dict(torch.load(model_path))
        model.eval()
        X_new_tensor = torch.tensor(X_new_scaled, dtype=torch.float32)
        # CRUCIAL FIX: Add .detach() before .numpy()
        probabilities = model(X_new_tensor).squeeze().detach().cpu().numpy()
    else: # Traditional ML models
        model = joblib.load(model_path)
        probabilities = model.predict_proba(X_new_scaled)[:, 1] if hasattr(model, "predict_proba") else (model.predict(X_new_scaled) > 0.5).astype(float)

    predictions = (probabilities > 0.5).astype(int)

    results_df = pd.DataFrame({
        'smiles': df_valid_smiles['smiles'].tolist(),
        'toxicity_probability': probabilities,
        'prediction': predictions
    })

    print("Prediction complete.")
    return results_df

if __name__ == "__main__":
    # Load necessary components: scaler, descriptor column names, and MLP best params
    try:
        scaler = joblib.load('scaler.pkl')
        descriptor_columns = joblib.load('descriptor_columns.pkl')
        best_hyperparameters_mlp = joblib.load('best_hyperparameters_mlp.pkl')
    except FileNotFoundError as e:
        print(f"Error loading required files: {e}. Ensure you have run 'main.py' first to generate these.")
        exit()
    except Exception as e:
        print(f"An unexpected error occurred during loading: {e}")
        exit()

    # Example SMILES for prediction
    new_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O", # Aspirin
        "C1=CC=C(C=C1)N", # Aniline
        "CCO" # Ethanol
    ]

    # --- Example Predictions with different models ---
    print("\n--- Example Predictions ---")

    # Predict with MLP
    try:
        predictions_mlp = predict_toxicity(
            new_smiles, 'mlp', 'toxicity_model.pth',
            scaler, descriptor_columns, mlp_hyperparams=best_hyperparameters_mlp
        )
        print("\nMLP Predictions:")
        print(predictions_mlp)
    except Exception as e:
        print(f"Failed to predict with MLP: {e}")

    # Predict with XGBoost
    try:
        predictions_xgb = predict_toxicity(
            new_smiles, 'xgboost', 'xgboost_model.joblib',
            scaler, descriptor_columns
        )
        print("\nXGBoost Predictions:")
        print(predictions_xgb)
    except Exception as e:
        print(f"Failed to predict with XGBoost: {e}")

    # Predict with Random Forest
    try:
        predictions_rf = predict_toxicity(
            new_smiles, 'random_forest', 'random_forest_model.joblib',
            scaler, descriptor_columns
        )
        print("\nRandom Forest Predictions:")
        print(predictions_rf)
    except Exception as e:
        print(f"Failed to predict with Random Forest: {e}")

    # Predict with SVC
    try:
        predictions_svc = predict_toxicity(
            new_smiles, 'svc', 'svc_model.joblib',
            scaler, descriptor_columns
        )
        print("\nSVC Predictions:")
        print(predictions_svc)
    except Exception as e:
        print(f"Failed to predict with SVC: {e}")

    # Predict with Logistic Regression
    try:
        predictions_lr = predict_toxicity(
            new_smiles, 'logistic_regression', 'logistic_regression_model.joblib',
            scaler, descriptor_columns
        )
        print("\nLogistic Regression Predictions:")
        print(predictions_lr)
    except Exception as e:
        print(f"Failed to predict with Logistic Regression: {e}")
