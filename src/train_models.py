import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from data_preprocessing import DataPreprocessor

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.feature_names = None
        
    def train_logistic_regression(self, X_train, y_train):
        """Train Logistic Regression model"""
        print("\n=== Training Logistic Regression ===")
        model = LogisticRegression(random_state=42, max_iter=1000, C=1.0)
        model.fit(X_train, y_train)
        self.models['Logistic Regression'] = model
        print("Logistic Regression trained successfully")
        return model
    
    def train_svm(self, X_train, y_train):
        """Train SVM model"""
        print("\n=== Training SVM ===")
        model = SVC(random_state=42, probability=True, C=10.0, kernel='rbf', gamma='scale')
        model.fit(X_train, y_train)
        self.models['SVM'] = model
        print("SVM trained successfully")
        return model
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        print("\n=== Training Random Forest ===")
        model = RandomForestClassifier(n_estimators=300, random_state=42, 
                                       max_depth=15, min_samples_split=10, min_samples_leaf=4)
        model.fit(X_train, y_train)
        self.models['Random Forest'] = model
        print("Random Forest trained successfully")
        return model
    
    def train_xgboost(self, X_train, y_train):
        """Train XGBoost model"""
        print("\n=== Training XGBoost ===")
        model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss',
                            n_estimators=300, max_depth=8, learning_rate=0.05, 
                            subsample=0.8, colsample_bytree=0.8)
        model.fit(X_train, y_train)
        self.models['XGBoost'] = model
        print("XGBoost trained successfully")
        return model
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate a single model"""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
        }
        
        self.results[model_name] = {
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        print(f"\n=== {model_name} Results ===")
        print(f"Accuracy: {metrics['Accuracy']:.4f}")
        print(f"Precision: {metrics['Precision']:.4f}")
        print(f"Recall: {metrics['Recall']:.4f}")
        print(f"F1-Score: {metrics['F1-Score']:.4f}")
        print(f"ROC-AUC: {metrics['ROC-AUC']:.4f}")
        
        return metrics
    
    def train_all_models(self, X_train, y_train):
        """Train all models"""
        self.train_logistic_regression(X_train, y_train)
        self.train_svm(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        self.train_xgboost(X_train, y_train)
        print("\n=== All models trained successfully ===")
    
    def evaluate_all_models(self, X_test, y_test):
        """Evaluate all models"""
        print("\n=== Evaluating All Models ===")
        for name, model in self.models.items():
            self.evaluate_model(model, X_test, y_test, name)
    
    def compare_models(self):
        """Compare all models and create visualization"""
        comparison_df = pd.DataFrame()
        
        for name, result in self.results.items():
            comparison_df[name] = [
                result['metrics']['Accuracy'],
                result['metrics']['Precision'],
                result['metrics']['Recall'],
                result['metrics']['F1-Score'],
                result['metrics']['ROC-AUC']
            ]
        
        comparison_df.index = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        
        print("\n=== Model Comparison ===")
        print(comparison_df)
        
        # Create comparison plot
        plots_dir = os.path.join(os.path.dirname(__file__), '..', 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        
        comparison_df.T.plot(kind='bar', figsize=(12, 6), rot=45)
        plt.title('Model Performance Comparison')
        plt.ylabel('Score')
        plt.xlabel('Model')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'model_comparison.png'))
        plt.close()
        
        # Create confusion matrices
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        
        for i, (name, result) in enumerate(self.results.items()):
            sns.heatmap(result['confusion_matrix'], annot=True, fmt='d', 
                       cmap='Blues', ax=axes[i])
            axes[i].set_title(f'{name} - Confusion Matrix')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'confusion_matrices.png'))
        plt.close()
        
        print(f"\nComparison plots saved to {plots_dir}")
        
        return comparison_df
    
    def save_models(self, models_dir):
        """Save all trained models"""
        os.makedirs(models_dir, exist_ok=True)
        
        for name, model in self.models.items():
            filename = name.lower().replace(' ', '_') + '.pkl'
            filepath = os.path.join(models_dir, filename)
            joblib.dump(model, filepath)
            print(f"Model saved: {filepath}")
        
        # Save scaler
        scaler_path = os.path.join(models_dir, 'scaler.pkl')
        joblib.dump(self.scaler, scaler_path)
        print(f"Scaler saved: {scaler_path}")
    
    def set_scaler(self, scaler):
        """Set the scaler for later use"""
        self.scaler = scaler
    
    def set_feature_names(self, feature_names):
        """Set feature names"""
        self.feature_names = feature_names

if __name__ == "__main__":
    # Initialize preprocessor and load data
    data_path = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'diabetes.csv')
    preprocessor = DataPreprocessor(data_path)
    preprocessor.load_data()
    X_train, X_test, y_train, y_test = preprocessor.preprocess_data()
    
    # Initialize trainer
    trainer = ModelTrainer()
    trainer.set_scaler(preprocessor.scaler)
    trainer.set_feature_names(preprocessor.get_feature_names())
    
    # Train all models
    trainer.train_all_models(X_train, y_train)
    
    # Evaluate all models
    trainer.evaluate_all_models(X_test, y_test)
    
    # Compare models
    comparison_df = trainer.compare_models()
    
    # Feature importance analysis
    print("\n=== Feature Importance Analysis ===")
    rf_model = trainer.models['Random Forest']
    feature_importance = pd.DataFrame({
        'Feature': preprocessor.get_feature_names(),
        'Importance': rf_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print(feature_importance)
    
    # Save models
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    trainer.save_models(models_dir)
    
    print("\n=== Training Complete ===")
