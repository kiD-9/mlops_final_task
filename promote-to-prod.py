# скрипт для продвижения staging → production после A/B теста
import mlflow
import sys
import logging

mlflow.set_tracking_uri("http://mlflow:5000")
logging.basicConfig(level=logging.INFO)

def promote_to_production():
    client = mlflow.MlflowClient()
    model_name = "IrisClassifier"
    
    try:
        staging_versions = client.get_latest_versions(model_name, stages=['staging'])
        if not staging_versions:
            logging.error("No staging model found!")
            return
        
        version = staging_versions[0].version
        logging.info(f"Promoting model v{version} to Production")
        
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Production"
        )
        logging.info(f"Model v{version} successfully promoted to Production!")
        
    except Exception as e:
        logging.error(f"Failed to promote model: {e}")

if __name__ == "__main__":
    promote_to_production()
