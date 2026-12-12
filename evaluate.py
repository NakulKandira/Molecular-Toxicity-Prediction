import torch
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, precision_score, recall_score
from torch.utils.data import DataLoader, TensorDataset
from model import ToxicityNN # Import the MLP model definition
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib # Import joblib for loading files
from traditional_models import evaluate_and_plot_traditional_model # Import evaluation for traditional models

def evaluate_mlp_model(model, X_test, y_test):
    """
    Evaluates the trained ToxicityNN (MLP) model on the test set.
    """
    print("\n--- Evaluating MLP Model ---")

    # Convert pandas DataFrames to PyTorch Tensors
    X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

    # Create a TensorDataset and DataLoader for the test set
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    model.eval() # Set model to evaluation mode
    all_predictions = []
    all_probabilities = []
    all_true_labels = []

    with torch.no_grad(): # Disable gradient calculation during evaluation
        for inputs, labels in test_loader:
            outputs = model(inputs)
            probabilities = outputs.squeeze().cpu().numpy()
            predictions = (probabilities > 0.5).astype(int) # Convert probabilities to binary predictions

            all_predictions.extend(predictions)
            all_probabilities.extend(probabilities)
            all_true_labels.extend(labels.squeeze().cpu().numpy())

    # Convert lists to numpy arrays for metric calculation
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    all_true_labels = np.array(all_true_labels)

    # Calculate evaluation metrics
    auc_roc = roc_auc_score(all_true_labels, all_probabilities)
    accuracy = accuracy_score(all_true_labels, all_predictions)
    cm = confusion_matrix(all_true_labels, all_predictions)
    precision = precision_score(all_true_labels, all_predictions)
    recall = recall_score(all_true_labels, all_predictions)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC-ROC: {auc_roc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print("Confusion Matrix:\n", cm)

    # Plot Confusion Matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Predicted Non-Toxic', 'Predicted Toxic'],
                yticklabels=['Actual Non-Toxic', 'Actual Toxic'])
    plt.title('Confusion Matrix for MLP Model')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.savefig('mlp_confusion_matrix.png')
    print("Confusion Matrix plot for MLP Model saved to 'mlp_confusion_matrix.png'")

    return auc_roc, accuracy, cm, precision, recall

if __name__ == "__main__":
    # Load preprocessed test data
    try:
        X_test = pd.read_csv('X_test_processed.csv') # Adjusted filename for clarity
        y_test = pd.read_csv('y_test_processed.csv').squeeze() # Adjusted filename for clarity
        kept_descriptor_columns = joblib.load('descriptor_columns.pkl')
        best_hyperparameters_mlp = joblib.load('best_hyperparameters_mlp.pkl') # Load MLP best params
    except FileNotFoundError:
        print("Error: Required files for evaluation (processed CSVs, .pkl files) not found. Please run 'main.py' first.")
        exit()

    # Ensure X_test has the same columns as the training data
    X_test_aligned = pd.DataFrame(columns=kept_descriptor_columns)
    for col in kept_descriptor_columns:
        if col in X_test.columns:
            X_test_aligned[col] = X_test[col]
        else:
            X_test_aligned[col] = 0 # Fill missing columns with 0
    X_test_aligned = X_test_aligned[kept_descriptor_columns]
    X_test_aligned = X_test_aligned.fillna(0) # Fill any remaining NaNs

    # --- Evaluate MLP Model ---
    input_dim = len(kept_descriptor_columns)
    mlp_model = ToxicityNN(
        input_dim,
        hidden_dim1=best_hyperparameters_mlp['hidden_dim1'],
        hidden_dim2=best_hyperparameters_mlp['hidden_dim2'],
        dropout_rate=best_hyperparameters_mlp['dropout_rate']
    )
    try:
        mlp_model.load_state_dict(torch.load('toxicity_model.pth'))
        mlp_model.eval()
        evaluate_mlp_model(mlp_model, X_test_aligned, y_test)
    except FileNotFoundError:
        print("Error: 'toxicity_model.pth' not found. Please run 'main.py' to train the MLP model.")
    except Exception as e:
        print(f"An error occurred during MLP evaluation: {e}")

    # --- Evaluate Traditional Models (Load and Evaluate) ---
    print("\n--- Evaluating Traditional Models ---")
    traditional_models_to_evaluate = {
        "XGBoost": "xgboost_model.joblib",
        "Random Forest": "random_forest_model.joblib",
        "SVC": "svc_model.joblib",
        "Logistic Regression": "logistic_regression_model.joblib"
    }

    for model_name, model_file in traditional_models_to_evaluate.items():
        try:
            model = joblib.load(model_file)
            evaluate_and_plot_traditional_model(model, X_test_aligned, y_test, model_name)
        except FileNotFoundError:
            print(f"Warning: {model_name} model file '{model_file}' not found. Please run 'main.py' to train this model.")
        except Exception as e:
            print(f"An error occurred during {model_name} evaluation: {e}")

    print("\nAll model evaluations complete.")
