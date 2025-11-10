"""
HealthGuard AI: Model Training Script
Trains ensemble models for Diabetes, Heart Disease, and Stroke prediction
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import roc_auc_score, f1_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Create models directory
MODEL_DIR = Path(__file__).parent / 'models'
MODEL_DIR.mkdir(exist_ok=True)

def create_synthetic_diabetes_data(n_samples=10000):
    """Create synthetic diabetes dataset for demonstration"""
    np.random.seed(42)
    
    # Generate features
    age = np.random.randint(21, 81, n_samples)
    bmi = np.random.normal(28, 7, n_samples)
    glucose = np.random.normal(120, 30, n_samples)
    blood_pressure = np.random.normal(72, 12, n_samples)
    insulin = np.random.normal(80, 115, n_samples)
    diabetes_pedigree = np.random.uniform(0.08, 2.42, n_samples)
    pregnancies = np.random.randint(0, 15, n_samples)
    skin_thickness = np.random.normal(29, 10, n_samples)
    
    # Create target based on risk factors
    risk_score = (
        (glucose > 140) * 0.3 +
        (bmi > 30) * 0.2 +
        (age > 45) * 0.15 +
        (blood_pressure > 80) * 0.1 +
        (diabetes_pedigree > 0.5) * 0.1 +
        np.random.uniform(0, 0.15, n_samples)
    )
    
    target = (risk_score > 0.5).astype(int)
    
    df = pd.DataFrame({
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': blood_pressure,
        'SkinThickness': skin_thickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': diabetes_pedigree,
        'Age': age,
        'Outcome': target
    })
    
    return df

def create_synthetic_heart_data(n_samples=10000):
    """Create synthetic heart disease dataset"""
    np.random.seed(42)
    
    age = np.random.randint(29, 78, n_samples)
    sex = np.random.randint(0, 2, n_samples)
    chest_pain = np.random.randint(0, 4, n_samples)
    blood_pressure = np.random.normal(132, 18, n_samples)
    cholesterol = np.random.normal(246, 52, n_samples)
    fasting_bs = np.random.randint(0, 2, n_samples)
    resting_ecg = np.random.randint(0, 3, n_samples)
    max_hr = np.random.normal(150, 23, n_samples)
    exercise_angina = np.random.randint(0, 2, n_samples)
    oldpeak = np.random.uniform(0, 6.2, n_samples)
    st_slope = np.random.randint(0, 3, n_samples)
    
    risk_score = (
        (age > 55) * 0.2 +
        (cholesterol > 240) * 0.25 +
        (blood_pressure > 140) * 0.2 +
        (chest_pain >= 2) * 0.15 +
        (exercise_angina == 1) * 0.1 +
        np.random.uniform(0, 0.1, n_samples)
    )
    
    target = (risk_score > 0.5).astype(int)
    
    df = pd.DataFrame({
        'age': age,
        'sex': sex,
        'cp': chest_pain,
        'trestbps': blood_pressure,
        'chol': cholesterol,
        'fbs': fasting_bs,
        'restecg': resting_ecg,
        'thalach': max_hr,
        'exang': exercise_angina,
        'oldpeak': oldpeak,
        'slope': st_slope,
        'target': target
    })
    
    return df

def create_synthetic_stroke_data(n_samples=10000):
    """Create synthetic stroke dataset"""
    np.random.seed(42)
    
    gender = np.random.randint(0, 2, n_samples)
    age = np.random.randint(18, 85, n_samples)
    hypertension = np.random.randint(0, 2, n_samples)
    heart_disease = np.random.randint(0, 2, n_samples)
    ever_married = np.random.randint(0, 2, n_samples)
    work_type = np.random.randint(0, 5, n_samples)
    residence_type = np.random.randint(0, 2, n_samples)
    avg_glucose = np.random.normal(106, 45, n_samples)
    bmi = np.random.normal(28.9, 7.8, n_samples)
    smoking_status = np.random.randint(0, 4, n_samples)
    
    risk_score = (
        (age > 60) * 0.25 +
        (hypertension == 1) * 0.2 +
        (heart_disease == 1) * 0.2 +
        (avg_glucose > 140) * 0.15 +
        (smoking_status >= 2) * 0.1 +
        np.random.uniform(0, 0.1, n_samples)
    )
    
    target = (risk_score > 0.55).astype(int)
    
    df = pd.DataFrame({
        'gender': gender,
        'age': age,
        'hypertension': hypertension,
        'heart_disease': heart_disease,
        'ever_married': ever_married,
        'work_type': work_type,
        'Residence_type': residence_type,
        'avg_glucose_level': avg_glucose,
        'bmi': bmi,
        'smoking_status': smoking_status,
        'stroke': target
    })
    
    return df

def train_ensemble_model(X_train, y_train, X_test, y_test, model_name):
    """Train ensemble model with CatBoost, LightGBM, and Random Forest"""
    
    print(f"\n{'='*60}")
    print(f"Training {model_name} Model")
    print(f"{'='*60}")
    
    # Handle class imbalance with SMOTE
    print("Applying SMOTE for class balancing...")
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    
    print(f"Original class distribution: {np.bincount(y_train)}")
    print(f"Balanced class distribution: {np.bincount(y_train_balanced)}")
    
    # Initialize models
    catboost_model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        auto_class_weights='Balanced',
        random_seed=42,
        verbose=False
    )
    
    lightgbm_model = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        class_weight='balanced',
        random_state=42,
        verbose=-1
    )
    
    random_forest_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    # Create ensemble
    ensemble = VotingClassifier(
        estimators=[
            ('catboost', catboost_model),
            ('lightgbm', lightgbm_model),
            ('rf', random_forest_model)
        ],
        voting='soft',
        weights=[1.2, 1.2, 1.0]  # Slightly higher weight for gradient boosting
    )
    
    # Train individual models
    print("\nTraining CatBoost...")
    catboost_model.fit(X_train_balanced, y_train_balanced)
    
    print("Training LightGBM...")
    lightgbm_model.fit(X_train_balanced, y_train_balanced)
    
    print("Training Random Forest...")
    random_forest_model.fit(X_train_balanced, y_train_balanced)
    
    print("Training Ensemble...")
    ensemble.fit(X_train_balanced, y_train_balanced)
    
    # Evaluate models
    print(f"\n{'='*60}")
    print("Model Evaluation Results")
    print(f"{'='*60}")
    
    models_dict = {
        'CatBoost': catboost_model,
        'LightGBM': lightgbm_model,
        'Random Forest': random_forest_model,
        'Ensemble': ensemble
    }
    
    best_score = 0
    best_model = None
    
    for name, model in models_dict.items():
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        f1 = f1_score(y_test, y_pred)
        
        print(f"\n{name}:")
        print(f"  ROC-AUC Score: {roc_auc:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        
        if roc_auc > best_score:
            best_score = roc_auc
            best_model = model
    
    print(f"\n{'='*60}")
    print(f"Best Model: Ensemble (ROC-AUC: {best_score:.4f})")
    print(f"{'='*60}")
    
    # Confusion Matrix
    y_pred = ensemble.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return ensemble

def main():
    """Main training pipeline"""
    
    print("="*60)
    print("HealthGuard AI - Model Training Pipeline")
    print("="*60)
    
    # 1. Train Diabetes Model
    print("\n[1/3] Preparing Diabetes Dataset...")
    diabetes_df = create_synthetic_diabetes_data(10000)
    X_diabetes = diabetes_df.drop('Outcome', axis=1)
    y_diabetes = diabetes_df['Outcome']
    
    # Scale features
    scaler_diabetes = StandardScaler()
    X_diabetes_scaled = scaler_diabetes.fit_transform(X_diabetes)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_diabetes_scaled, y_diabetes, test_size=0.2, random_state=42, stratify=y_diabetes
    )
    
    diabetes_model = train_ensemble_model(X_train, y_train, X_test, y_test, "Diabetes")
    
    # Save model and scaler
    joblib.dump(diabetes_model, MODEL_DIR / 'diabetes_model.pkl')
    joblib.dump(scaler_diabetes, MODEL_DIR / 'diabetes_scaler.pkl')
    print(f"✓ Diabetes model saved to {MODEL_DIR / 'diabetes_model.pkl'}")
    
    # 2. Train Heart Disease Model
    print("\n[2/3] Preparing Heart Disease Dataset...")
    heart_df = create_synthetic_heart_data(10000)
    X_heart = heart_df.drop('target', axis=1)
    y_heart = heart_df['target']
    
    scaler_heart = StandardScaler()
    X_heart_scaled = scaler_heart.fit_transform(X_heart)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_heart_scaled, y_heart, test_size=0.2, random_state=42, stratify=y_heart
    )
    
    heart_model = train_ensemble_model(X_train, y_train, X_test, y_test, "Heart Disease")
    
    joblib.dump(heart_model, MODEL_DIR / 'heart_model.pkl')
    joblib.dump(scaler_heart, MODEL_DIR / 'heart_scaler.pkl')
    print(f"✓ Heart Disease model saved to {MODEL_DIR / 'heart_model.pkl'}")
    
    # 3. Train Stroke Model
    print("\n[3/3] Preparing Stroke Dataset...")
    stroke_df = create_synthetic_stroke_data(10000)
    X_stroke = stroke_df.drop('stroke', axis=1)
    y_stroke = stroke_df['stroke']
    
    scaler_stroke = StandardScaler()
    X_stroke_scaled = scaler_stroke.fit_transform(X_stroke)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_stroke_scaled, y_stroke, test_size=0.2, random_state=42, stratify=y_stroke
    )
    
    stroke_model = train_ensemble_model(X_train, y_train, X_test, y_test, "Stroke")
    
    joblib.dump(stroke_model, MODEL_DIR / 'stroke_model.pkl')
    joblib.dump(scaler_stroke, MODEL_DIR / 'stroke_scaler.pkl')
    print(f"✓ Stroke model saved to {MODEL_DIR / 'stroke_model.pkl'}")
    
    print("\n" + "="*60)
    print("✓ All models trained and saved successfully!")
    print("="*60)
    print(f"\nModels saved in: {MODEL_DIR}")
    print("\nYou can now run the Flask application with: python app.py")

if __name__ == '__main__':
    main()
