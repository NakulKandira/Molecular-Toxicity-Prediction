import pandas as pd
import torch
import joblib
import optuna

from data_preparation import load_split_data # Changed import
from descriptor_calculation import calculate_descriptors
from preprocessing import preprocess_data
from model import ToxicityNN
from train import train_model
from evaluate import evaluate_mlp_model # Changed import to specific MLP eval
from traditional_models import ( # Import traditional model training functions
    train_and_evaluate_xgboost,
    train_and_evaluate_random_forest,
    train_and_evaluate_svc,
    train_and_evaluate_logistic_regression
)
from predict import predict_toxicity

# Global variables to store preprocessed data for Optuna objective
X_train_global = None
y_train_global = None
X_valid_global = None # Added valid set
y_valid_global = None # Added valid set
X_test_global = None
y_test_global = None
input_dim_global = None
descriptor_columns_global = None
scaler_global = None

def objective(trial):
    """
    Optuna objective function to optimize hyperparameters for MLP.
    It trains and evaluates the MLP model with suggested hyperparameters and returns the VALIDATION accuracy.
    """
    global X_train_global, y_train_global, X_valid_global, y_valid_global, X_test_global, y_test_global, input_dim_global

    # Suggest hyperparameters
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
    epochs = trial.suggest_int('epochs', 100, 400) # Epochs range changed to 100 to 400
    hidden_dim1 = trial.suggest_categorical('hidden_dim1', [256, 512, 1024])
    hidden_dim2 = trial.suggest_categorical('hidden_dim2', [128, 256, 512])
    dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.5)

    # Train the model with suggested hyperparameters, using validation set for Optuna's objective
    # train_model now returns the model and its final validation accuracy
    _, valid_accuracy = train_model(
        X_train_global, y_train_global, X_valid_global, y_valid_global, X_test_global, y_test_global, # Pass all sets
        input_dim_global,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        hidden_dim1=hidden_dim1,
        hidden_dim2=hidden_dim2,
        dropout_rate=dropout_rate,
        save_plots=False # Do not save plots for every Optuna trial
    )

    return valid_accuracy

def run_full_workflow(n_trials=50, skip_optuna_if_params_exist=True): 
    """
    Runs the complete toxicity prediction workflow, including Optuna hyperparameter tuning,
    and training/evaluation of multiple models.
    """
    global X_train_global, y_train_global, X_valid_global, y_valid_global, X_test_global, y_test_global, input_dim_global, descriptor_columns_global, scaler_global

    print("--- Starting Full Toxicity Prediction Workflow ---")

    # 1. Data Preparation (Loading pre-split data)
    print("\nStep 1: Data Preparation (Loading pre-split real-world data)...")
    train_df, valid_df, test_df = load_split_data(
        train_file='train.csv', valid_file='valid.csv', test_file='test.csv'
    )

    # 2. Descriptor Calculation
    print("\nStep 2: Descriptor Calculation...")
    # Calculate descriptors for each set
    train_df_desc = calculate_descriptors(train_df)
    valid_df_desc = calculate_descriptors(valid_df)
    test_df_desc = calculate_descriptors(test_df)

    # 3. Preprocessing (store globally for Optuna)
    print("\nStep 3: Data Preprocessing...")
    X_train_global, X_valid_global, X_test_global, y_train_global, y_valid_global, y_test_global, scaler_global, descriptor_columns_global = preprocess_data(
        train_df_desc, valid_df_desc, test_df_desc
    )
    # Save processed data for traditional models and future use
    X_train_global.to_csv('X_train_processed.csv', index=False)
    X_valid_global.to_csv('X_valid_processed.csv', index=False)
    X_test_global.to_csv('X_test_processed.csv', index=False)
    y_train_global.to_csv('y_train_processed.csv', index=False)
    y_valid_global.to_csv('y_valid_processed.csv', index=False)
    y_test_global.to_csv('y_test_processed.csv', index=False)
    joblib.dump(scaler_global, 'scaler.pkl')
    joblib.dump(descriptor_columns_global, 'descriptor_columns.pkl')
    print("Preprocessed data, scaler, and descriptor column names saved.")

    input_dim_global = len(descriptor_columns_global)

    # 4. Hyperparameter Tuning with Optuna for MLP
    best_hyperparameters_mlp = None
    if skip_optuna_if_params_exist:
        try:
            best_hyperparameters_mlp = joblib.load('best_hyperparameters_mlp.pkl')
            print("\nStep 4: Skipping Optuna tuning. Loaded best MLP hyperparameters from 'best_hyperparameters_mlp.pkl'.")
        except FileNotFoundError:
            print(f"\nStep 4: Hyperparameter Tuning with Optuna (running {n_trials} trials)...")
            study = optuna.create_study(direction='maximize') # Maximize validation accuracy
            study.optimize(objective, n_trials=n_trials)

            print("\n--- Optuna Optimization Complete ---")
            print(f"Best trial: Value (Validation Accuracy): {study.best_value:.4f}")
            print("Best trial: Params: ")
            for key, value in study.best_trial.params.items():
                print(f"    {key}: {value}")
            best_hyperparameters_mlp = study.best_trial.params
            joblib.dump(best_hyperparameters_mlp, 'best_hyperparameters_mlp.pkl')
            print("Best MLP hyperparameters saved to 'best_hyperparameters_mlp.pkl'")
    else:
        print(f"\nStep 4: Hyperparameter Tuning with Optuna (running {n_trials} trials)...")
        study = optuna.create_study(direction='maximize') # Maximize validation accuracy
        study.optimize(objective, n_trials=n_trials)

        print("\n--- Optuna Optimization Complete ---")
        print(f"Best trial: Value (Validation Accuracy): {study.best_value:.4f}")
        print("Best trial: Params: ")
        for key, value in study.best_trial.params.items():
            print(f"    {key}: {value}")
        best_hyperparameters_mlp = study.best_trial.params
        joblib.dump(best_hyperparameters_mlp, 'best_hyperparameters_mlp.pkl')
        print("Best MLP hyperparameters saved to 'best_hyperparameters_mlp.pkl'")


    # 5. Train the final MLP model with the best hyperparameters
    print("\nStep 5: Training final MLP model with best hyperparameters...")
    final_mlp_model, _ = train_model(
        X_train_global, y_train_global, X_valid_global, y_valid_global, X_test_global, y_test_global, # Pass all sets
        input_dim_global,
        epochs=best_hyperparameters_mlp['epochs'],
        batch_size=best_hyperparameters_mlp['batch_size'],
        learning_rate=best_hyperparameters_mlp['learning_rate'],
        hidden_dim1=best_hyperparameters_mlp['hidden_dim1'],
        hidden_dim2=best_hyperparameters_mlp['hidden_dim2'],
        dropout_rate=best_hyperparameters_mlp['dropout_rate'],
        save_plots=True # Save plots for the final best MLP model
    )
    torch.save(final_mlp_model.state_dict(), 'toxicity_model.pth')
    print("Final trained MLP model saved to 'toxicity_model.pth'")

    # 6. Train and Evaluate Traditional Models
    print("\nStep 6: Training and Evaluating Traditional Models...")
    # These functions save their own models and plot confusion matrices
    train_and_evaluate_xgboost(X_train_global, y_train_global, X_test_global, y_test_global)
    train_and_evaluate_random_forest(X_train_global, y_train_global, X_test_global, y_test_global)
    train_and_evaluate_svc(X_train_global, y_train_global, X_test_global, y_test_global)
    train_and_evaluate_logistic_regression(X_train_global, y_train_global, X_test_global, y_test_global)


    # 7. Final Evaluation Summary (calling evaluate.py functions)
    print("\nStep 7: Final Evaluation Summary (MLP and Traditional Models)...")
    # This will load the saved models and print detailed metrics and plots
    # Note: evaluate.py's __main__ block already handles loading and calling eval functions
    # For orchestration, we just need to confirm it can be run
    print("Run 'python evaluate.py' separately to get a consolidated evaluation report.")


    # 8. Example Prediction
    print("\nStep 8: Example Prediction for new SMILES...")
    new_smiles_for_prediction = [
        "CC(=O)Oc1ccccc1C(=O)O", # Aspirin
        "C1=CC=C(C=C1)N", # Aniline
        "CCO" # Ethanol
    ]
    print("\n--- Example Predictions with MLP ---")
    predictions_mlp = predict_toxicity(
        new_smiles_for_prediction, 'mlp', 'toxicity_model.pth',
        scaler_global, descriptor_columns_global, mlp_hyperparams=best_hyperparameters_mlp
    )
    print(predictions_mlp)

    print("\n--- Example Predictions with XGBoost ---")
    predictions_xgb = predict_toxicity(
        new_smiles_for_prediction, 'xgboost', 'xgboost_model.joblib',
        scaler_global, descriptor_columns_global
    )
    print(predictions_xgb)

    print("\n--- Example Predictions with Random Forest ---")
    predictions_rf = predict_toxicity(
        new_smiles_for_prediction, 'random_forest', 'random_forest_model.joblib',
        scaler_global, descriptor_columns_global
    )
    print(predictions_rf)

    print("\n--- Example Predictions with SVC ---")
    predictions_svc = predict_toxicity(
        new_smiles_for_prediction, 'svc', 'svc_model.joblib',
        scaler_global, descriptor_columns_global
    )
    print(predictions_svc)

    print("\n--- Example Predictions with Logistic Regression ---")
    predictions_lr = predict_toxicity(
        new_smiles_for_prediction, 'logistic_regression', 'logistic_regression_model.joblib',
        scaler_global, descriptor_columns_global
    )
    print(predictions_lr)


    print("\n--- Full Workflow Complete ---")

if __name__ == "__main__":
    run_full_workflow(
        n_trials=50, # Number of Optuna trials to run
        skip_optuna_if_params_exist=True # Set to False to always run Optuna tuning
    )
