from airflow import DAG
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.utils.dates import days_ago
import pandas as pd
import numpy as np
import logging
import os
from pycaret.classification import setup, compare_models, finalize_model, save_model

dag = DAG(
    'iris_drift_monitoring',
    default_args={'retries': 2},
    description='Daily Iris data drift check and PyCaret retraining',
    schedule_interval='@daily',
    start_date=days_ago(1),
    catchup=False,
    tags=['mlops', 'drift', 'iris']
)

def psi(expected, actual, buckets=10):
    """Population Stability Index"""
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
    logging.info(f"✓ Loaded {len(reference)} ref, {len(current)} current samples")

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

def retrain_iris_model(**context):
    cur_records = context['ti'].xcom_pull(key='current_data')
    current = pd.DataFrame(cur_records)
    
    logging.info("🚀 Starting PyCaret retraining...")
    
    s = setup(
        data=current, 
        target='species', 
        train_size=0.8, 
        session_id=123,
        log_experiment=True,
        verbose=False
    )
    
    best_model = compare_models(n_select=1)
    final_model = finalize_model(best_model)
    
    # Сохранить
    save_model(final_model, '/models/iris_retrained.pkl')
    logging.info("✅ PyCaret model retrained and saved!")

def no_drift(**context):
    psi_val = context['ti'].xcom_pull(key='max_psi')
    logging.info(f"✅ No drift. Max PSI: {psi_val:.4f}")

# Задачи
load_task = PythonOperator(task_id='load_iris_data', python_callable=load_iris_data, dag=dag)
check_task = BranchPythonOperator(task_id='check_drift', python_callable=check_drift, dag=dag)
retrain_task = PythonOperator(task_id='retrain_model', python_callable=retrain_iris_model, dag=dag)
no_drift_task = PythonOperator(task_id='no_drift', python_callable=no_drift, dag=dag)

load_task >> check_task >> [retrain_task, no_drift_task]
