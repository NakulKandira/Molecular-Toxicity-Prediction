import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score # Import KFold and cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

def evaluate_and_plot_traditional_model(model, X_test, y_test, model_name):
    """
    Evaluates a traditional ML model and plots its confusion matrix.
    """
    print(f"\n--- Evaluating {model_name} on Test Set ---")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    accuracy = accuracy_score(y_test, y_pred)
    auc_roc = roc_auc_score(y_test, y_prob) if y_prob is not None and len(np.unique(y_test)) > 1 else "N/A"
    cm = confusion_matrix(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0) # zero_division=0 to handle cases with no positive predictions
    recall = recall_score(y_test, y_pred, zero_division=0)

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
    plt.title(f'Confusion Matrix for {model_name}')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.savefig(f'{model_name.lower().replace(" ", "_")}_confusion_matrix.png')
    print(f"Confusion Matrix plot for {model_name} saved to '{model_name.lower().replace(' ', '_')}_confusion_matrix.png'")

    return accuracy, auc_roc, cm, precision, recall


def train_and_evaluate_xgboost(X_train, y_train, X_test, y_test, n_splits=5, save_model=True):
    print("\nTraining XGBoost Classifier with K-Fold Cross-Validation...")
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

    # Perform K-Fold Cross-Validation on the training data
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='accuracy', n_jobs=-1)

    print(f"XGBoost K-Fold Cross-Validation Accuracy (n_splits={n_splits}): {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")

    # Train the final model on the entire training set
    model.fit(X_train, y_train)
    if save_model:
        joblib.dump(model, 'xgboost_model.joblib')
        print("XGBoost model saved to 'xgboost_model.joblib'")
    return evaluate_and_plot_traditional_model(model, X_test, y_test, "XGBoost")

def train_and_evaluate_random_forest(X_train, y_train, X_test, y_test, n_splits=5, save_model=True):
    print("\nTraining Random Forest Classifier with K-Fold Cross-Validation...")
    model = RandomForestClassifier(random_state=42, n_estimators=100, n_jobs=-1)

    # Perform K-Fold Cross-Validation on the training data
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='accuracy', n_jobs=-1)

    print(f"Random Forest K-Fold Cross-Validation Accuracy (n_splits={n_splits}): {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")

    # Train the final model on the entire training set
    model.fit(X_train, y_train)
    if save_model:
        joblib.dump(model, 'random_forest_model.joblib')
        print("Random Forest model saved to 'random_forest_model.joblib'")
    return evaluate_and_plot_traditional_model(model, X_test, y_test, "Random Forest")

def train_and_evaluate_svc(X_train, y_train, X_test, y_test, n_splits=3, save_model=True): # SVC can be slower, so fewer splits
    print("\nTraining Support Vector Classifier (SVC) with K-Fold Cross-Validation...")
    model = SVC(random_state=42, probability=True) # probability=True is needed for predict_proba

    # Perform K-Fold Cross-Validation on the training data
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='accuracy', n_jobs=-1)

    print(f"SVC K-Fold Cross-Validation Accuracy (n_splits={n_splits}): {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")

    # Train the final model on the entire training set
    model.fit(X_train, y_train)
    if save_model:
        joblib.dump(model, 'svc_model.joblib')
        print("SVC model saved to 'svc_model.joblib'")
    return evaluate_and_plot_traditional_model(model, X_test, y_test, "SVC")

def train_and_evaluate_logistic_regression(X_train, y_train, X_test, y_test, n_splits=5, save_model=True):
    print("\nTraining Logistic Regression Classifier with K-Fold Cross-Validation...")
    model = LogisticRegression(random_state=42, solver='liblinear', max_iter=1000)

    # Perform K-Fold Cross-Validation on the training data
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='accuracy', n_jobs=-1)

    print(f"Logistic Regression K-Fold Cross-Validation Accuracy (n_splits={n_splits}): {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")

    # Train the final model on the entire training set
    model.fit(X_train, y_train)
    if save_model:
        joblib.dump(model, 'logistic_regression_model.joblib')
        print("Logistic Regression model saved to 'logistic_regression_model.joblib'")
    return evaluate_and_plot_traditional_model(model, X_test, y_test, "Logistic Regression")

if __name__ == "__main__":
    print("This script defines functions for traditional ML models.")
    print("It is typically run via main.py for full workflow orchestration.")
    # Example dummy data for standalone test:
    # from sklearn.datasets import make_classification
    # from sklearn.model_selection import train_test_split
    # X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, n_redundant=5, random_state=42)
    # X_train_dummy, X_test_dummy, y_train_dummy, y_test_dummy = train_test_split(X, y, test_size=0.2, random_state=42)
    # train_and_evaluate_xgboost(pd.DataFrame(X_train_dummy), pd.Series(y_train_dummy), pd.DataFrame(X_test_dummy), pd.Series(y_test_dummy), save_model=False)
