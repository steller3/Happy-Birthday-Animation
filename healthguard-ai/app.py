"""
HealthGuard AI: Multi-Disease Risk Assessment Platform
Flask Application Main Entry Point
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
import os
from pathlib import Path

app = Flask(__name__)
app.config['SECRET_KEY'] = 'healthguard-ai-secret-key-2024'

# Model paths
MODEL_DIR = Path(__file__).parent / 'models'

# Load models (will be created after training)
models = {
    'diabetes': None,
    'heart': None,
    'stroke': None
}

def load_models():
    """Load trained models if they exist"""
    global models
    try:
        if (MODEL_DIR / 'diabetes_model.pkl').exists():
            models['diabetes'] = joblib.load(MODEL_DIR / 'diabetes_model.pkl')
        if (MODEL_DIR / 'heart_model.pkl').exists():
            models['heart'] = joblib.load(MODEL_DIR / 'heart_model.pkl')
        if (MODEL_DIR / 'stroke_model.pkl').exists():
            models['stroke'] = joblib.load(MODEL_DIR / 'stroke_model.pkl')
        print("✓ Models loaded successfully")
    except Exception as e:
        print(f"⚠ Warning: Could not load models - {e}")

def get_risk_level(probability):
    """Convert probability to risk level"""
    if probability >= 0.70:
        return 'High Risk', 'danger'
    elif probability >= 0.40:
        return 'Moderate Risk', 'warning'
    else:
        return 'Low Risk', 'success'

def get_recommendations(disease, risk_level, features):
    """Generate personalized health recommendations"""
    recommendations = []
    
    if disease == 'diabetes':
        if features.get('glucose', 0) > 140:
            recommendations.append("Monitor blood glucose levels regularly")
        if features.get('bmi', 0) > 30:
            recommendations.append("Consider weight management program")
        recommendations.append("Maintain a balanced diet low in refined sugars")
        recommendations.append("Exercise at least 30 minutes daily")
        
    elif disease == 'heart':
        if features.get('blood_pressure', 0) > 140:
            recommendations.append("Monitor blood pressure regularly")
        if features.get('cholesterol', 0) > 240:
            recommendations.append("Reduce cholesterol through diet and exercise")
        recommendations.append("Reduce sodium intake")
        recommendations.append("Engage in cardiovascular exercise")
        
    elif disease == 'stroke':
        if features.get('hypertension', 0) == 1:
            recommendations.append("Manage hypertension with medication and lifestyle")
        recommendations.append("Quit smoking if applicable")
        recommendations.append("Limit alcohol consumption")
        recommendations.append("Maintain healthy weight and exercise regularly")
    
    if risk_level == 'High Risk':
        recommendations.insert(0, "⚠️ URGENT: Consult a healthcare provider immediately")
    elif risk_level == 'Moderate Risk':
        recommendations.insert(0, "Schedule a medical checkup within 2 weeks")
    
    return recommendations

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/predict/diabetes', methods=['GET', 'POST'])
def predict_diabetes():
    """Diabetes prediction page and API"""
    if request.method == 'GET':
        return render_template('diabetes.html')
    
    try:
        # Get form data
        data = request.get_json() if request.is_json else request.form
        
        # Extract features
        features = {
            'age': float(data.get('age', 0)),
            'bmi': float(data.get('bmi', 0)),
            'glucose': float(data.get('glucose', 0)),
            'blood_pressure': float(data.get('blood_pressure', 0)),
            'insulin': float(data.get('insulin', 0)),
            'diabetes_pedigree': float(data.get('diabetes_pedigree', 0.5)),
            'pregnancies': float(data.get('pregnancies', 0)),
            'skin_thickness': float(data.get('skin_thickness', 0))
        }
        
        # Create feature array
        feature_array = np.array([[
            features['pregnancies'],
            features['glucose'],
            features['blood_pressure'],
            features['skin_thickness'],
            features['insulin'],
            features['bmi'],
            features['diabetes_pedigree'],
            features['age']
        ]])
        
        # Make prediction
        if models['diabetes'] is not None:
            probability = models['diabetes'].predict_proba(feature_array)[0][1]
        else:
            # Demo prediction using simple heuristic
            risk_score = 0
            if features['glucose'] > 140: risk_score += 0.3
            if features['bmi'] > 30: risk_score += 0.2
            if features['age'] > 45: risk_score += 0.15
            if features['blood_pressure'] > 80: risk_score += 0.1
            probability = min(risk_score, 0.95)
        
        risk_level, risk_class = get_risk_level(probability)
        recommendations = get_recommendations('diabetes', risk_level, features)
        
        result = {
            'probability': float(probability * 100),
            'risk_level': risk_level,
            'risk_class': risk_class,
            'recommendations': recommendations,
            'features': features
        }
        
        if request.is_json:
            return jsonify(result)
        else:
            return render_template('result.html', 
                                 disease='Diabetes',
                                 result=result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict/heart', methods=['GET', 'POST'])
def predict_heart():
    """Heart disease prediction page and API"""
    if request.method == 'GET':
        return render_template('heart.html')
    
    try:
        data = request.get_json() if request.is_json else request.form
        
        features = {
            'age': float(data.get('age', 0)),
            'sex': int(data.get('sex', 1)),
            'chest_pain': int(data.get('chest_pain', 0)),
            'blood_pressure': float(data.get('blood_pressure', 0)),
            'cholesterol': float(data.get('cholesterol', 0)),
            'fasting_bs': int(data.get('fasting_bs', 0)),
            'resting_ecg': int(data.get('resting_ecg', 0)),
            'max_hr': float(data.get('max_hr', 0)),
            'exercise_angina': int(data.get('exercise_angina', 0)),
            'oldpeak': float(data.get('oldpeak', 0)),
            'st_slope': int(data.get('st_slope', 0))
        }
        
        feature_array = np.array([[
            features['age'],
            features['sex'],
            features['chest_pain'],
            features['blood_pressure'],
            features['cholesterol'],
            features['fasting_bs'],
            features['resting_ecg'],
            features['max_hr'],
            features['exercise_angina'],
            features['oldpeak'],
            features['st_slope']
        ]])
        
        if models['heart'] is not None:
            probability = models['heart'].predict_proba(feature_array)[0][1]
        else:
            # Demo prediction
            risk_score = 0
            if features['age'] > 55: risk_score += 0.2
            if features['cholesterol'] > 240: risk_score += 0.25
            if features['blood_pressure'] > 140: risk_score += 0.2
            if features['chest_pain'] >= 2: risk_score += 0.15
            if features['exercise_angina'] == 1: risk_score += 0.1
            probability = min(risk_score, 0.95)
        
        risk_level, risk_class = get_risk_level(probability)
        recommendations = get_recommendations('heart', risk_level, features)
        
        result = {
            'probability': float(probability * 100),
            'risk_level': risk_level,
            'risk_class': risk_class,
            'recommendations': recommendations,
            'features': features
        }
        
        if request.is_json:
            return jsonify(result)
        else:
            return render_template('result.html',
                                 disease='Heart Disease',
                                 result=result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict/stroke', methods=['GET', 'POST'])
def predict_stroke():
    """Stroke prediction page and API"""
    if request.method == 'GET':
        return render_template('stroke.html')
    
    try:
        data = request.get_json() if request.is_json else request.form
        
        features = {
            'age': float(data.get('age', 0)),
            'hypertension': int(data.get('hypertension', 0)),
            'heart_disease': int(data.get('heart_disease', 0)),
            'avg_glucose': float(data.get('avg_glucose', 0)),
            'bmi': float(data.get('bmi', 0)),
            'gender': int(data.get('gender', 1)),
            'ever_married': int(data.get('ever_married', 0)),
            'work_type': int(data.get('work_type', 0)),
            'residence_type': int(data.get('residence_type', 0)),
            'smoking_status': int(data.get('smoking_status', 0))
        }
        
        feature_array = np.array([[
            features['gender'],
            features['age'],
            features['hypertension'],
            features['heart_disease'],
            features['ever_married'],
            features['work_type'],
            features['residence_type'],
            features['avg_glucose'],
            features['bmi'],
            features['smoking_status']
        ]])
        
        if models['stroke'] is not None:
            probability = models['stroke'].predict_proba(feature_array)[0][1]
        else:
            # Demo prediction
            risk_score = 0
            if features['age'] > 60: risk_score += 0.25
            if features['hypertension'] == 1: risk_score += 0.2
            if features['heart_disease'] == 1: risk_score += 0.2
            if features['avg_glucose'] > 140: risk_score += 0.15
            if features['smoking_status'] >= 2: risk_score += 0.1
            probability = min(risk_score, 0.95)
        
        risk_level, risk_class = get_risk_level(probability)
        recommendations = get_recommendations('stroke', risk_level, features)
        
        result = {
            'probability': float(probability * 100),
            'risk_level': risk_level,
            'risk_class': risk_class,
            'recommendations': recommendations,
            'features': features
        }
        
        if request.is_json:
            return jsonify(result)
        else:
            return render_template('result.html',
                                 disease='Stroke',
                                 result=result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(500)
def server_error(e):
    return render_template('500.html'), 500

if __name__ == '__main__':
    # Create models directory if it doesn't exist
    MODEL_DIR.mkdir(exist_ok=True)
    
    # Load models
    load_models()
    
    # Run app
    app.run(debug=True, host='0.0.0.0', port=5000)
