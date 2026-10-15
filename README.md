# MLOps Project: Hotel Reservation Cancellation Prediction

An end-to-end MLOps project that predicts whether a hotel reservation will be canceled. The project includes a data ingestion and machine learning pipeline, experiment tracking with MLflow, a Flask web application for predictions, and Docker and Jenkins deployment files.

## Project Overview

The pipeline downloads hotel reservation data from Google Cloud Storage, prepares the data, trains and evaluates a LightGBM classifier, and saves the trained model. The Flask app loads that model and accepts reservation details through a web form.

## Features

- Downloads the dataset from Google Cloud Storage
- Splits the data into training and test sets
- Encodes categorical columns
- Applies log transformations to highly skewed numerical columns
- Balances data with SMOTE
- Selects features using Random Forest feature importance
- Tunes a LightGBM classifier with `RandomizedSearchCV`
- Logs model artifacts, parameters, and evaluation metrics with MLflow
- Provides a Flask web form for making predictions
- Includes Docker and Jenkins deployment configuration

## Tech Stack

- Python
- Flask
- LightGBM
- scikit-learn
- imbalanced-learn
- MLflow
- Google Cloud Storage
- Docker
- Jenkins
- Google Cloud Run

## Repository Structure

```text
.
├── application.py
├── pipeline/
│   └── training_pipeline.py
├── src/
│   ├── custom_exception.py
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── logger.py
│   └── model_training.py
├── config/
│   ├── config.yaml
│   ├── model_params.py
│   └── paths_config.py
├── artifacts/
│   ├── models/
│   ├── processed/
│   └── raw/
├── templates/
│   └── index.html
├── static/
│   └── style.css
├── Dockerfile
├── Jenkinsfile
├── requirements.txt
└── setup.py
```

## Getting Started

### Prerequisites

- Python 3.10 or newer
- Access to a Google Cloud Storage bucket containing the hotel reservation CSV
- Google Cloud CLI, if you need to authenticate with Google Cloud locally

### Clone the Repository

```bash
git clone https://github.com/chetanparagi/MLOPS-PROJECT.git
cd MLOPS-PROJECT
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configure Google Cloud Storage

The bucket name, source CSV filename, and train/test split settings are defined in `config/config.yaml`. Update the configuration to use a Google Cloud Storage bucket and object that you can access.

Authenticate locally with Application Default Credentials:

```bash
gcloud auth application-default login
```

The authenticated account or service account needs permission to read the configured bucket and file.

## Run the Training Pipeline

From the repository root, run:

```bash
python pipeline/training_pipeline.py
```

The pipeline runs the following stages:

1. Downloads the CSV file from Google Cloud Storage.
2. Splits the source data into training and test sets.
3. Encodes categorical columns and transforms skewed numerical features.
4. Balances the data with SMOTE and selects features.
5. Tunes and evaluates a LightGBM classifier.
6. Logs the run information with MLflow and saves the trained model.

Generated files are written to the paths configured in `config/paths_config.py`, including the model at `artifacts/models/lgbm_model.pkl`.

## Run the Flask Prediction App

The app expects a trained model at the configured model path. Once the model is available, start the app:

```bash
python application.py
```

Open [http://localhost:8080](http://localhost:8080) in your browser, enter the reservation details, and submit the form to see the prediction.

## Prediction Inputs

The web form collects these reservation features:

- Lead time
- Number of special requests
- Average price per room
- Arrival month
- Arrival date
- Market segment
- Number of weeknights
- Number of weekend nights
- Meal plan
- Reserved room type

The app displays whether the model predicts that the reservation will be canceled.

## MLflow Tracking

The training code uses MLflow to record training runs, model parameters, evaluation metrics, and artifacts. Tracking behavior depends on the MLflow configuration in the environment where the pipeline runs.

## Docker and Jenkins

The repository includes a `Dockerfile` and `Jenkinsfile` as starting points for containerization and CI/CD.

Before using them, update the configuration for your own environment, including:

- Git repository URL
- Google Cloud project and deployment settings
- Container registry
- Jenkins credential IDs
- Access to the Google Cloud Storage dataset

The training pipeline requires access to Google Cloud Storage. Make sure the required credentials are available to the environment that runs training.

## Configuration

- `config/config.yaml` — Google Cloud Storage bucket and dataset settings, train/test ratio, and preprocessing settings
- `config/paths_config.py` — local paths for raw data, processed data, and the trained model
- `config/model_params.py` — LightGBM search parameters and randomized search settings

## Security

- Do not commit service account keys, access tokens, passwords, or other secrets.
- Use environment-managed credentials or your cloud provider’s secret manager.
- Review deployment permissions before exposing the prediction service publicly.

## Limitations

- Predictions depend on the dataset, preprocessing, and model version used during training.
- The model output is an estimate and should be reviewed before being used for operational decisions.
- Reproducing results requires access to the source dataset and compatible package versions.
