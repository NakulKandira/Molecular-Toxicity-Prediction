# Molecular Toxicity Prediction Using Molecular Descriptors and Deep Learning

A machine-learning project that predicts molecular toxicity from chemical structures represented by SMILES strings. The project calculates molecular descriptors, trains a PyTorch multilayer perceptron (MLP), and compares its performance with traditional machine-learning classifiers.

> **Project type:** Academic / portfolio project  
> **Primary language:** Python  
> **Core approach:** Molecular descriptor-based toxicity prediction

---

## Table of Contents

- [Overview](#overview)
- [Objectives](#objectives)
- [Workflow](#workflow)
- [Models](#models)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Saved Model Artifacts](#saved-model-artifacts)
- [Evaluation and Results](#evaluation-and-results)
- [Reproducibility Notes](#reproducibility-notes)
- [Limitations and Responsible Use](#limitations-and-responsible-use)
- [Future Improvements](#future-improvements)

---

## Overview

Molecular toxicity prediction is an important task in computational chemistry and early-stage drug discovery. Experimental toxicity testing can be expensive and time-consuming, so computational models can help screen compounds and prioritise molecules for further investigation.

This project uses **SMILES (Simplified Molecular Input Line Entry System)** strings as the molecular input. A descriptor-calculation pipeline converts the molecular structures into numerical features that can be processed by machine-learning algorithms.

A PyTorch MLP is trained and tuned using Optuna. Its performance is compared with four traditional classifiers:

- Logistic Regression
- Support Vector Classifier (SVC)
- Random Forest
- XGBoost

The repository also includes preprocessing, evaluation, prediction, saved model artifacts, and visualisations.

## Objectives

1. Convert molecular structures represented as SMILES into numerical molecular descriptors.
2. Prepare and preprocess descriptor-based datasets for model training.
3. Develop a neural-network model using PyTorch.
4. Tune MLP hyperparameters using Optuna.
5. Compare the neural network against traditional machine-learning models.
6. Evaluate model performance using validation and test data.
7. Save trained models and preprocessing artifacts for reuse during prediction.

## Workflow

```mermaid
flowchart TD
    A[Input molecular structures / SMILES] --> B[Descriptor calculation]
    B --> C[Data preparation]
    C --> D[Preprocessing and scaling]
    D --> E[Train / validation / test datasets]
    E --> F[PyTorch MLP]
    E --> G[Logistic Regression]
    E --> H[Random Forest]
    E --> I[SVC]
    E --> J[XGBoost]
    F --> K[Model evaluation]
    G --> K
    H --> K
    I --> K
    J --> K
    K --> L[Metrics, confusion matrices and saved models]
    L --> M[Prediction]
```

The diagram represents the overall project workflow. Refer to the Python scripts for the exact implementation and execution order.

## Models

### 1. PyTorch MLP

The main deep-learning model is a multilayer perceptron built with PyTorch. It receives the processed molecular descriptor vector and learns relationships between descriptor values and the toxicity target.

**Hyperparameter optimisation:** Optuna was used to search for suitable MLP training configurations. The project experiment used 50 Optuna trials.

### 2. Traditional machine-learning models

The MLP is compared with the following algorithms:

| Model | Purpose |
|---|---|
| Logistic Regression | Linear classification baseline |
| Support Vector Classifier (SVC) | Kernel-based classification |
| Random Forest | Tree-ensemble classification |
| XGBoost | Gradient-boosted tree classification |
| PyTorch MLP | Neural-network classification |

The comparison helps assess whether the neural network provides an advantage over established machine-learning approaches on the prepared dataset.

## Dataset

The project experiment used **2,900 records**, divided as follows:

| Split | Records |
|---|---:|
| Training | 1,740 |
| Validation | 578 |
| Test | 582 |
| **Total** | **2,900** |

The project uses molecular structures represented by SMILES and descriptor-based feature tables.

### Dataset files

The working project may contain the following raw split files:

- `train.csv`
- `valid.csv`
- `test.csv`

The processed feature and target files are:

- `X_train_processed.csv`
- `X_valid_processed.csv`
- `X_test_processed.csv`
- `y_train_processed.csv`
- `y_valid_processed.csv`
- `y_test_processed.csv`

**Dataset availability:** Dataset files may be excluded from the public repository because of file size, licensing, or redistribution restrictions. In that case, obtain the data from its authorised source and prepare the expected files using the project's data-preparation scripts. Do not assume that the repository contains the original dataset.

> Add the original dataset name, source URL, licence, target definition, and citation here before publishing the repository if those details are available. They are intentionally not guessed in this README.

## Project Structure

The following is the main project structure based on the files used in this project. Dataset files and generated artifacts may be present locally but need not all be committed to GitHub.

```text
Molecular-Toxicity-Prediction/
│
├── main.py
├── train.py
├── predict.py
├── evaluate.py
│
├── descriptor_calculation.py
├── data_preparation.py
├── preprocessing.py
├── model.py
├── traditional_models.py
│
├── data.ipynb
├── requirements.txt
├── README.md
├── .gitignore
│
├── toxicity_model.pth
├── scaler.pkl
├── descriptor_columns.pkl
├── best_hyperparameters_mlp.pkl
│
├── logistic_regression_model.joblib
├── random_forest_model.joblib
├── svc_model.joblib
├── xgboost_model.joblib
│
├── mlp_training_metrics.png
├── logistic_regression_confusion_matrix.png
├── random_forest_confusion_matrix.png
├── svc_confusion_matrix.png
└── xgboost_confusion_matrix.png
```

### Main scripts

| File | Responsibility |
|---|---|
| `main.py` | Main project workflow / entry point |
| `descriptor_calculation.py` | Molecular descriptor calculation |
| `data_preparation.py` | Dataset preparation |
| `preprocessing.py` | Feature preprocessing |
| `model.py` | PyTorch MLP definition |
| `train.py` | Model training and tuning workflow |
| `traditional_models.py` | Traditional classifier training |
| `evaluate.py` | Model evaluation |
| `predict.py` | Prediction workflow |
| `data.ipynb` | Notebook-based exploration and experiments |

## Technology Stack

- **Python** — project implementation
- **RDKit** — cheminformatics and molecular representation handling
- **Mordred** — molecular descriptor calculation, where used by the configured pipeline
- **PyTorch** — multilayer perceptron
- **Optuna** — hyperparameter optimisation
- **Scikit-learn** — preprocessing, model training and evaluation
- **XGBoost** — gradient-boosted decision-tree model
- **Pandas / NumPy** — data processing
- **Matplotlib** — plots and evaluation visualisations

The authoritative dependency list is `requirements.txt`.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/NakulKandira/Molecular-Toxicity-Prediction.git
cd Molecular-Toxicity-Prediction
```

### 2. Create a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Some cheminformatics packages, particularly RDKit, can have operating-system and Python-version compatibility requirements. Follow the installation guidance for the package versions specified in `requirements.txt` if installation fails.

## Running the Project

The repository includes separate scripts for the main workflow, training, evaluation, and prediction.

Start by checking the available project entry point:

```bash
python main.py
```

Individual workflow scripts are available:

```bash
python train.py
python evaluate.py
python predict.py
```

These commands assume the scripts are configured to run directly. Check the relevant script for required input paths, configuration values, or command-line arguments before running an individual stage.

For prediction, use the same descriptor columns, feature ordering, and preprocessing configuration used during training. The saved scaler and descriptor-column metadata are provided for this purpose.

## Saved Model Artifacts

The repository may include the following generated artifacts:

| Artifact | Description |
|---|---|
| `toxicity_model.pth` | Saved PyTorch MLP weights |
| `scaler.pkl` | Saved feature-scaling object |
| `descriptor_columns.pkl` | Descriptor-column metadata |
| `best_hyperparameters_mlp.pkl` | Saved MLP hyperparameter configuration |
| `logistic_regression_model.joblib` | Trained Logistic Regression model |
| `random_forest_model.joblib` | Trained Random Forest model |
| `svc_model.joblib` | Trained SVC model |
| `xgboost_model.joblib` | Trained XGBoost model |

Use compatible dependency versions when loading saved PyTorch, pickle, or joblib artifacts. Only load pickle/joblib files from sources you trust.

## Evaluation and Results

The project includes visual evaluation outputs:

- `mlp_training_metrics.png`
- `logistic_regression_confusion_matrix.png`
- `random_forest_confusion_matrix.png`
- `svc_confusion_matrix.png`
- `xgboost_confusion_matrix.png`

These plots are intended to make model behaviour and comparative evaluation easier to inspect.

### Results summary

Add the final held-out test metrics to this section after verifying them from the output of `evaluate.py`. Recommended metrics for a classification task include:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC, where probability scores are available
- Confusion matrix

Do not compare models using training performance alone. Use the validation set for model selection and report final performance on the held-out test set. Include the positive-class definition and decision threshold when reporting classification metrics.

## Reproducibility Notes

For a reproducible experiment:

1. Use the dependency versions recorded in `requirements.txt`.
2. Keep the original train, validation, and test split separate.
3. Apply preprocessing fitted on the training data to validation and test data.
4. Preserve the descriptor-column order between training and prediction.
5. Record random seeds and model configuration used for each run.
6. Do not use the test set for hyperparameter tuning or model selection.
7. Record the dataset source, version, and any filtering steps.

The project experiment also used k-fold cross-validation. Report the number of folds and the corresponding mean and standard deviation when adding those results to the repository.

## Limitations and Responsible Use

- Model predictions are computational estimates and are not experimental confirmation of toxicity.
- Performance depends on the dataset, target definition, molecular representation, descriptor coverage, and train/test distribution.
- Predictions for molecules that differ substantially from the training data may be unreliable.
- This project is intended for academic and research demonstration. It must not be used as the sole basis for clinical, regulatory, or safety decisions.

## Future Improvements

Potential extensions include:

- Validate model performance on additional external datasets.
- Add applicability-domain or out-of-distribution checks.
- Compare descriptor-based models with molecular graph neural networks.
- Improve interpretability with molecular feature explanations.
- Add a user interface for entering SMILES and viewing prediction results.
- Expand the evaluation with external validation and calibration analysis.

---

## Author

**Nakul Kandira**  
B.Tech — Computer Science and Engineering  
Specialisation: Artificial Intelligence and Machine Learning  
JECRC University

## License

This project is distributed under the MIT License if the repository includes the accompanying `LICENSE` file. Review and retain the license only if you have the rights to license all code and included materials.
