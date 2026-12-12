import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from model import ToxicityNN # Import the MLP model definition
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, roc_auc_score

def train_model(X_train, y_train, X_valid, y_valid, X_test, y_test, input_dim, epochs=10, batch_size=32, learning_rate=0.001, hidden_dim1=512, hidden_dim2=256, dropout_rate=0.3, save_plots=False):
    """
    Trains the ToxicityNN (MLP) model and tracks training, validation, and test metrics.
    Accepts hyperparameters for tuning.
    """
    # Convert pandas DataFrames to PyTorch Tensors
    X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
    X_valid_tensor = torch.tensor(X_valid.values, dtype=torch.float32)
    y_valid_tensor = torch.tensor(y_valid.values, dtype=torch.float32).view(-1, 1)
    X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

    # Create TensorDatasets and DataLoaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_dataset = TensorDataset(X_valid_tensor, y_valid_tensor)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Initialize the model, loss function, and optimizer with tunable hyperparameters
    model = ToxicityNN(input_dim, hidden_dim1=hidden_dim1, hidden_dim2=hidden_dim2, dropout_rate=dropout_rate)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Store metrics for plotting
    train_losses = []
    train_accuracies = []
    valid_losses = []
    valid_accuracies = []
    test_losses = [] # To store final test loss after each epoch
    test_accuracies = [] # To store final test accuracy after each epoch

    # Training loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        all_train_preds = []
        all_train_labels = []

        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            all_train_preds.extend((outputs.squeeze() > 0.5).cpu().numpy())
            all_train_labels.extend(labels.squeeze().cpu().numpy())

        epoch_train_loss = running_loss / len(train_dataset)
        epoch_train_accuracy = accuracy_score(all_train_labels, all_train_preds)
        train_losses.append(epoch_train_loss)
        train_accuracies.append(epoch_train_accuracy)

        # Evaluate on validation set
        model.eval()
        valid_running_loss = 0.0
        all_valid_preds = []
        all_valid_labels = []
        with torch.no_grad():
            for inputs, labels in valid_loader:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                valid_running_loss += loss.item() * inputs.size(0)
                all_valid_preds.extend((outputs.squeeze() > 0.5).cpu().numpy())
                all_valid_labels.extend(labels.squeeze().cpu().numpy())

        epoch_valid_loss = valid_running_loss / len(valid_dataset)
        epoch_valid_accuracy = accuracy_score(all_valid_labels, all_valid_preds)
        valid_losses.append(epoch_valid_loss)
        valid_accuracies.append(epoch_valid_accuracy)

        # Evaluate on test set (for plotting purposes of the best model)
        test_running_loss = 0.0
        all_test_preds = []
        all_test_labels = []
        with torch.no_grad():
            for inputs, labels in test_loader:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                test_running_loss += loss.item() * inputs.size(0)
                all_test_preds.extend((outputs.squeeze() > 0.5).cpu().numpy())
                all_test_labels.extend(labels.squeeze().cpu().numpy())

        epoch_test_loss = test_running_loss / len(test_dataset)
        epoch_test_accuracy = accuracy_score(all_test_labels, all_test_preds)
        test_losses.append(epoch_test_loss)
        test_accuracies.append(epoch_test_accuracy)


        # print(f"Epoch {epoch+1}/{epochs}, Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_accuracy:.4f}, Valid Loss: {epoch_valid_loss:.4f}, Valid Acc: {epoch_valid_accuracy:.4f}, Test Acc: {epoch_test_accuracy:.4f}")

    if save_plots:
        print("Model training complete. Saving plots...")
        plt.figure(figsize=(18, 6)) # Increased figure size

        # Plotting Loss
        plt.subplot(1, 3, 1)
        sns.lineplot(x=range(1, epochs + 1), y=train_losses, label='Train Loss', color='blue')
        sns.lineplot(x=range(1, epochs + 1), y=valid_losses, label='Validation Loss', color='orange')
        sns.lineplot(x=range(1, epochs + 1), y=test_losses, label='Test Loss', color='red', linestyle='--') # Test loss
        plt.title('Training, Validation, and Test Loss over Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True)
        plt.legend()

        # Plotting Accuracy
        plt.subplot(1, 3, 2)
        sns.lineplot(x=range(1, epochs + 1), y=train_accuracies, label='Train Accuracy', color='blue')
        sns.lineplot(x=range(1, epochs + 1), y=valid_accuracies, label='Validation Accuracy', color='orange')
        sns.lineplot(x=range(1, epochs + 1), y=test_accuracies, label='Test Accuracy', color='red', linestyle='--') # Test accuracy
        plt.title('Training, Validation, and Test Accuracy over Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.grid(True)
        plt.legend()

        # Placeholder for AUC-ROC (if needed, would require more logic to track per epoch)
        plt.subplot(1, 3, 3)
        plt.text(0.5, 0.5, 'AUC-ROC Plot (Not tracked per epoch)\nFinal AUC-ROC will be in evaluation', horizontalalignment='center', verticalalignment='center', transform=plt.gca().transAxes)
        plt.title('AUC-ROC over Epochs (Conceptual)')
        plt.axis('off') # Hide axes for placeholder

        plt.tight_layout()
        plt.savefig('mlp_training_metrics.png')
        print("MLP training metrics plot saved to 'mlp_training_metrics.png'")

    return model, epoch_valid_accuracy # Return model and its final validation accuracy for Optuna
