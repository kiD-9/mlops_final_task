from airflow import DAG
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.utils.dates import days_ago
import pandas as pd
import numpy as np
import logging
import os
import mlflow
from pycaret.classification import setup, compare_models, finalize_model, save_model, pull

mlflow.set_tracking_uri("http://mlflow:5000")
mlflow.set_experiment("/iris_drift_detection")

dag = DAG(
    'iris_drift_monitoring',
    default_args={'retries': 2},
    description='Daily Iris data drift check, PyCaret retraining + MLflow registry',
    schedule_interval='@daily',
    start_date=days_ago(1),
    catchup=False,
    tags=['mlops', 'drift', 'iris', 'mlflow']
)

def psi(expected, actual, buckets=10):
    expected = np.array(expected)
    actual = np.array(actual)
    
    breaks = np.linspace(expected.min(), expected.max(), buckets + 1)
    
    exp_hist, _ = np.histogram(expected, bins=breaks)
    act_hist, _ = np.histogram(actual, bins=breaks)
    
    exp_prop = exp_hist / len(expected)
    act_prop = act_hist / len(actual)
    
    psi_val = np.sum((exp_prop - act_prop) * np.log((exp_prop + 1e-15) / (act_prop + 1e-15)))
    return abs(psi_val)

def load_iris_data(**context):
    reference = pd.read_csv('/data/train_iris.csv')
    current = pd.read_csv('/data/current_iris.csv')
    
    context['ti'].xcom_push(key='reference_data', value=reference.to_dict('records'))
    context['ti'].xcom_push(key='current_data', value=current.to_dict('records'))
    context['ti'].xcom_push(key='features', value=reference.drop('species', axis=1).columns.tolist())
    logging.info(f"Loaded {len(reference)} ref, {len(current)} current samples")

def check_drift(**context):
    ref_records = context['ti'].xcom_pull(key='reference_data')
    cur_records = context['ti'].xcom_pull(key='current_data')
    features = context['ti'].xcom_pull(key='features')
    
    reference = pd.DataFrame(ref_records)
    current = pd.DataFrame(cur_records)
    
    max_psi = 0
    psi_results = {}
    
    for feature in features:
        psi_val = psi(reference[feature], current[feature])
        psi_results[feature] = psi_val
        max_psi = max(max_psi, psi_val)
        logging.info(f"PSI {feature}: {psi_val:.4f}")
    
    drift_detected = max_psi > 0.2
    logging.info(f"Max PSI: {max_psi:.4f} → Drift: {drift_detected}")
    
    context['ti'].xcom_push(key='drift_detected', value=drift_detected)
    context['ti'].xcom_push(key='max_psi', value=max_psi)
    
    return 'retrain_model' if drift_detected else 'no_drift'

def retrain_and_log_mlflow(**context):
    cur_records = context['ti'].xcom_pull(key='current_data')
    current = pd.DataFrame(cur_records)

    with mlflow.start_run(run_name="iris_retrained"):
        logging.info("Starting PyCaret retraining with MLflow...")
        
        s = setup(
            data=current, 
            target='species', 
            train_size=0.8, 
            session_id=123,
            verbose=False
        )
        
        best_model = compare_models(n_select=1)
        final_model = finalize_model(best_model)
        
        metrics_df = pull()
        accuracy = float(metrics_df['Accuracy'].iloc[0])
        recall = float(metrics_df['Recall'].iloc[0])
    
        mlflow.log_params(best_model.get_params())
        mlflow.log_metric("Accuracy", accuracy)
        mlflow.log_metric("Recall", recall)
        
        mlflow.sklearn.log_model(final_model, "iris_model")
        
        save_model(final_model, '/models/iris_retrained.pkl')
        
        run_id = mlflow.active_run().info.run_id
        model_uri = f"runs:/{run_id}/iris_model"
        
        context['ti'].xcom_push(key='mlflow_run_id', value=run_id)
        context['ti'].xcom_push(key='model_uri', value=model_uri)
        context['ti'].xcom_push(key='accuracy', value=accuracy)
        
        logging.info(f"✅ MLflow run: {run_id}")
        logging.info(f"✅ Model URI: {model_uri}")

def register_staging_model(**context):
    run_id = context['ti'].xcom_pull(key='mlflow_run_id')
    model_uri = context['ti'].xcom_pull(key='model_uri')
    accuracy = context['ti'].xcom_pull(key='accuracy')
    
    logging.info(f"Registering model from run {run_id} with accuracy {accuracy:.4f}")
    
    client = mlflow.MlflowClient()
    model_name = "IrisClassifier"
    
    if accuracy > 0.95:
        model_version = mlflow.register_model(model_uri, model_name)
        
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="staging"
        )
        
        context['ti'].xcom_push(key='model_version', value=model_version.version)
        logging.info(f"Model {model_version.version} registered and moved to STAGING")
    else:
        logging.warning(f"Model accuracy {accuracy:.4f} too low, skipping registration")

def no_drift(**context):
    psi_val = context['ti'].xcom_pull(key='max_psi')
    logging.info(f"No drift. Max PSI: {psi_val:.4f}")

load_task = PythonOperator(task_id='load_iris_data', python_callable=load_iris_data, dag=dag)
check_task = BranchPythonOperator(task_id='check_drift', python_callable=check_drift, dag=dag)
retrain_task = PythonOperator(task_id='retrain_model', python_callable=retrain_and_log_mlflow, dag=dag)
register_task = PythonOperator(task_id='register_staging', python_callable=register_staging_model, dag=dag)
no_drift_task = PythonOperator(task_id='no_drift', python_callable=no_drift, dag=dag)

load_task >> check_task >> [retrain_task, no_drift_task]
retrain_task >> register_task