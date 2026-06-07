import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler

class DiseasePredictor:
    def __init__(self, models_dir):
        self.models_dir = models_dir
        self.models = {}
        self.scaler = None
        self.feature_names = [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
        ]
        self.load_models()
        
    def load_models(self):
        """Load all trained models"""
        model_files = {
            'Logistic Regression': 'logistic_regression.pkl',
            'SVM': 'svm.pkl',
            'Random Forest': 'random_forest.pkl',
            'XGBoost': 'xgboost.pkl'
        }
        
        for name, filename in model_files.items():
            filepath = os.path.join(self.models_dir, filename)
            if os.path.exists(filepath):
                self.models[name] = joblib.load(filepath)
                print(f"Loaded: {name}")
            else:
                print(f"Warning: {filename} not found")
        
        # Load scaler
        scaler_path = os.path.join(self.models_dir, 'scaler.pkl')
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            print("Loaded: Scaler")
        else:
            print("Warning: Scaler not found")
    
    def predict_single(self, model_name, features):
        """Make prediction for a single patient using specified model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Available models: {list(self.models.keys())}")
        
        if self.scaler is None:
            raise ValueError("Scaler not loaded")
        
        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)
        
        # Scale features (convert to DataFrame with feature names to avoid warning)
        features_df = pd.DataFrame(features_array, columns=self.feature_names)
        features_scaled = self.scaler.transform(features_df)
        
        # Make prediction
        model = self.models[model_name]
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1]
        
        return {
            'model': model_name,
            'prediction': int(prediction),
            'probability': float(probability),
            'diagnosis': 'Diabetes' if prediction == 1 else 'No Diabetes'
        }
    
    def predict_all_models(self, features):
        """Make prediction using all available models"""
        if self.scaler is None:
            raise ValueError("Scaler not loaded")
        
        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)
        
        # Scale features (convert to DataFrame with feature names to avoid warning)
        features_df = pd.DataFrame(features_array, columns=self.feature_names)
        features_scaled = self.scaler.transform(features_df)
        
        results = {}
        for name, model in self.models.items():
            prediction = model.predict(features_scaled)[0]
            probability = model.predict_proba(features_scaled)[0][1]
            
            results[name] = {
                'prediction': int(prediction),
                'probability': float(probability),
                'diagnosis': 'Diabetes' if prediction == 1 else 'No Diabetes'
            }
        
        return results
    
    def predict_from_dict(self, patient_data):
        """Make prediction from a dictionary of patient data"""
        features = [patient_data.get(feature, 0) for feature in self.feature_names]
        return self.predict_all_models(features)
    
    def interactive_predict(self):
        """Interactive prediction from user input"""
        print("\n=== Disease Prediction System ===")
        print("Enter patient medical data:")
        
        features = []
        for feature in self.feature_names:
            while True:
                try:
                    value = float(input(f"{feature}: "))
                    features.append(value)
                    break
                except ValueError:
                    print("Please enter a valid number")
        
        print("\n=== Predictions ===")
        results = self.predict_all_models(features)
        
        for model_name, result in results.items():
            print(f"\n{model_name}:")
            print(f"  Prediction: {result['diagnosis']}")
            print(f"  Probability: {result['probability']:.4f}")
        
        # Calculate average probability
        avg_prob = np.mean([r['probability'] for r in results.values()])
        avg_diagnosis = 'Diabetes' if avg_prob > 0.5 else 'No Diabetes'
        print(f"\n=== Ensemble (Average) ===")
        print(f"  Prediction: {avg_diagnosis}")
        print(f"  Average Probability: {avg_prob:.4f}")

def example_usage():
    """Example usage of the predictor"""
    # Initialize predictor
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    predictor = DiseasePredictor(models_dir)
    
    # Example patient data
    example_patient = {
        'Pregnancies': 2,
        'Glucose': 120,
        'BloodPressure': 70,
        'SkinThickness': 25,
        'Insulin': 100,
        'BMI': 28.5,
        'DiabetesPedigreeFunction': 0.5,
        'Age': 35
    }
    
    print("\n=== Example Patient Prediction ===")
    print("Patient Data:")
    for key, value in example_patient.items():
        print(f"  {key}: {value}")
    
    results = predictor.predict_from_dict(example_patient)
    
    print("\nPredictions:")
    for model_name, result in results.items():
        print(f"\n{model_name}:")
        print(f"  Prediction: {result['diagnosis']}")
        print(f"  Probability: {result['probability']:.4f}")
    
    # Calculate ensemble prediction
    avg_prob = np.mean([r['probability'] for r in results.values()])
    avg_diagnosis = 'Diabetes' if avg_prob > 0.5 else 'No Diabetes'
    print(f"\nEnsemble Prediction: {avg_diagnosis} (Probability: {avg_prob:.4f})")

if __name__ == "__main__":
    # Check if models exist
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    
    if not os.path.exists(models_dir) or len(os.listdir(models_dir)) == 0:
        print("Models not found. Please train models first by running:")
        print("python src/train_models.py")
    else:
        # Run example
        example_usage()
        
        # Optionally run interactive mode
        use_interactive = input("\nWould you like to make a prediction? (y/n): ").lower()
        if use_interactive == 'y':
            predictor = DiseasePredictor(models_dir)
            predictor.interactive_predict()
