import os
import pickle
import logging
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model and scaler with error handling
try:
    model_path = os.path.join(BASE_DIR, 'model.pkl')
    scaler_path = os.path.join(BASE_DIR, 'scaler.pkl')
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    
    logger.info("Model and scaler loaded successfully")
except FileNotFoundError as e:
    logger.error(f"Model files not found: {e}")
    raise
except Exception as e:
    logger.error(f"Error loading model: {e}")
    raise

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS

# Input validation ranges
VALIDATION_RANGES = {
    'age': (0, 120),
    'bp': (60, 200),
    'glucose': (50, 400),
    'bmi': (10, 60),
    'heart_rate': (40, 200)
}

def validate_input(data):
    """Validate input data"""
    required_fields = ['age', 'bp', 'glucose', 'bmi', 'heart_rate']
    
    # Check for missing fields
    missing = [field for field in required_fields if field not in data]
    if missing:
        return False, f"Missing fields: {', '.join(missing)}"
    
    # Validate ranges
    for field, (min_val, max_val) in VALIDATION_RANGES.items():
        value = data[field]
        
        # Check if numeric
        try:
            value = float(value)
        except (ValueError, TypeError):
            return False, f"{field} must be a number"
        
        # Check range
        if not min_val <= value <= max_val:
            return False, f"{field} must be between {min_val} and {max_val}"
    
    return True, None

def get_suggestions(risk):
    """Get Ayurvedic and Yoga suggestions based on risk level"""
    suggestions = {
        'Low': {
            'Ayurveda': 'Balanced diet with Triphala, Tulsi tea.',
            'Yoga': 'Surya Namaskar, Pranayama daily.'
        },
        'Medium': {
            'Ayurveda': 'Include turmeric milk, amla.',
            'Yoga': 'Bhujangasana, Viparita Karani.'
        },
        'High': {
            'Ayurveda': 'Consult Ayurvedic practitioner.',
            'Yoga': 'Restorative yoga and deep breathing.'
        }
    }
    return suggestions.get(risk, suggestions['High'])

@app.route('/', methods=['GET'])
def home():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'Health Risk Prediction API',
        'version': '1.0'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Predict health risk and provide suggestions"""
    try:
        # Check content type
        if not request.is_json:
            return jsonify({'error': 'Content-Type must be application/json'}), 400
        
        data = request.json
        logger.info(f"Received data: {data}")
        
        # Validate input
        is_valid, error_msg = validate_input(data)
        if not is_valid:
            logger.error(f"Validation error: {error_msg}")
            return jsonify({'error': error_msg}), 400
        
        # Prepare features
        features = np.array([[
            float(data['age']),
            float(data['bp']),
            float(data['glucose']),
            float(data['bmi']),
            float(data['heart_rate'])
        ]])
        
        # Scale and predict
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        
        # Convert numpy int64 to Python int
        prediction = int(prediction)
        
        # Map numeric prediction to risk level
        risk_mapping = {0: 'Low', 1: 'Medium', 2: 'High'}
        risk_level = risk_mapping.get(prediction, 'Unknown')
        
        # Get suggestions
        suggestions = get_suggestions(risk_level)
        
        logger.info(f"Prediction made: {risk_level} (raw: {prediction})")
        
        return jsonify({
            'success': True,
            'risk': risk_level,
            'suggestions': suggestions,
            'input': data
        })
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}", exc_info=True)
        return jsonify({
            'success': False,
            'error': 'An error occurred during prediction',
            'details': str(e)
        }), 500

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=True, host='0.0.0.0', port=port)