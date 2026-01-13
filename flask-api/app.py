from flask import Flask, request, jsonify
import mlflow
import numpy as np
import logging
import os
from datetime import datetime
import json

app = Flask(__name__)

mlflow.set_tracking_uri("http://mlflow:5000")
MODEL_NAME = "IrisClassifier"
TRAFFIC_SPLIT = float(os.getenv('B_TRAFFIC_RATIO', '0.3'))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_model(stage):
    try:
        client = mlflow.MlflowClient()
        model_name = "IrisClassifier"
        
        versions = client.get_latest_versions(model_name, stages=[stage])
        if not versions:
            return None
            
        version = versions[0]
        model_uri = f"models:/{model_name}/{version.version}"
        
        model = mlflow.pyfunc.load_model(model_uri)
        logger.info(f"✅ Loaded {stage} v{version.version}")
        return model
        
    except Exception as e:
        logger.error(f"{stage} load failed: {e}")
        return None

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy"})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json"}), 400
            
        data = request.get_json(force=True)
        features = data['features']
        
        logger.info(f"Predict request: {features}")
        # A/B split
        use_staging = np.random.random() < TRAFFIC_SPLIT
        stage = 'staging' if use_staging else 'Production'
        
        model = load_model(stage)
        if model is None:
            return jsonify({"error": f"Model {stage} not available"}), 503
        
        prediction = model.predict([features])[0]
        
        # Логирование
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'model_stage': stage,
            'features': features,
            'prediction': int(prediction)
        }
        logger.info(json.dumps(log_entry))
        
        return jsonify({
            'prediction': int(prediction),
            'model_stage': stage,
            'traffic_split': TRAFFIC_SPLIT
        })
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/traffic', methods=['POST'])
def set_traffic():
    global TRAFFIC_SPLIT
    new_ratio = request.json.get('b_ratio', 0.3)
    TRAFFIC_SPLIT = max(0, min(1, new_ratio))
    os.environ['B_TRAFFIC_RATIO'] = str(TRAFFIC_SPLIT)
    logger.info(f"Traffic split updated to B: {TRAFFIC_SPLIT}")
    return jsonify({'status': 'updated', 'b_ratio': TRAFFIC_SPLIT})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=False)