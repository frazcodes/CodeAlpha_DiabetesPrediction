import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os

class DataPreprocessor:
    def __init__(self, data_path):
        self.data_path = data_path
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load the dataset"""
        self.data = pd.read_csv(self.data_path)
        print(f"Dataset loaded successfully with shape: {self.data.shape}")
        return self.data
    
    def explore_data(self):
        """Explore the dataset"""
        print("\n=== Dataset Info ===")
        print(self.data.info())
        
        print("\n=== Statistical Summary ===")
        print(self.data.describe())
        
        print("\n=== Missing Values ===")
        print(self.data.isnull().sum())
        
        print("\n=== Target Distribution ===")
        target_col = 'Outcome' if 'Outcome' in self.data.columns else 'Diagnosis'
        print(self.data[target_col].value_counts())
        
        # Create visualizations
        self._create_visualizations()
        
    def _create_visualizations(self):
        """Create data visualization plots"""
        # Create plots directory if it doesn't exist
        plots_dir = os.path.join(os.path.dirname(self.data_path), '..', 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        
        target_col = 'Outcome' if 'Outcome' in self.data.columns else 'Diagnosis'
        
        # Correlation heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(self.data.corr(), annot=True, cmap='coolwarm', fmt='.2f')
        plt.title('Feature Correlation Heatmap')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'correlation_heatmap.png'))
        plt.close()
        
        # Distribution of features
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.ravel()
        
        for i, column in enumerate(self.data.columns[:-1]):
            axes[i].hist(self.data[column], bins=30, alpha=0.7)
            axes[i].set_title(column)
            axes[i].set_xlabel('Value')
            axes[i].set_ylabel('Frequency')
        
        axes[8].hist(self.data[target_col], bins=2, alpha=0.7)
        axes[8].set_title(f'{target_col} Distribution')
        axes[8].set_xlabel(target_col)
        axes[8].set_ylabel('Count')
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'feature_distributions.png'))
        plt.close()
        
        # Box plots for each feature
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.ravel()
        
        for i, column in enumerate(self.data.columns[:-1]):
            sns.boxplot(x=target_col, y=column, data=self.data, ax=axes[i])
            axes[i].set_title(f'{column} by {target_col}')
        
        axes[8].axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'boxplots_by_diagnosis.png'))
        plt.close()
        
        print(f"\nVisualizations saved to {plots_dir}")
        
    def preprocess_data(self):
        """Preprocess the data for modeling"""
        # Separate features and target
        target_col = 'Outcome' if 'Outcome' in self.data.columns else 'Diagnosis'
        X = self.data.drop(target_col, axis=1)
        y = self.data[target_col]
        
        # Handle zeros in medical measurements (replace with median)
        for column in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']:
            if column in X.columns:
                zero_count = (X[column] == 0).sum()
                if zero_count > 0:
                    median_val = X[X[column] > 0][column].median()
                    X[column] = X[column].replace(0, median_val)
                    print(f"Replaced {zero_count} zeros in {column} with median: {median_val:.2f}")
        
        # Handle negative values (replace with median of positive values)
        for column in X.columns:
            if (X[column] < 0).any():
                median_val = X[X[column] >= 0][column].median()
                X[column] = X[column].apply(lambda x: median_val if x < 0 else x)
                print(f"Replaced negative values in {column} with median: {median_val:.2f}")
        
        # Handle extreme outliers using IQR method
        for column in X.columns:
            Q1 = X[column].quantile(0.25)
            Q3 = X[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            outliers = ((X[column] < lower_bound) | (X[column] > upper_bound)).sum()
            if outliers > 0:
                median_val = X[column].median()
                X[column] = X[column].clip(lower=lower_bound, upper=upper_bound)
                print(f"Clipped {outliers} outliers in {column}")
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\n=== Data Split ===")
        print(f"Training set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}")
        
        # Scale the features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("\nData preprocessing completed successfully")
        
        return (self.X_train_scaled, self.X_test_scaled, 
                self.y_train, self.y_test)
    
    def get_feature_names(self):
        """Return feature names"""
        target_col = 'Outcome' if 'Outcome' in self.data.columns else 'Diagnosis'
        return self.data.drop(target_col, axis=1).columns.tolist()

if __name__ == "__main__":
    # Initialize preprocessor
    data_path = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'diabetes.csv')
    preprocessor = DataPreprocessor(data_path)
    
    # Load and explore data
    preprocessor.load_data()
    preprocessor.explore_data()
    
    # Preprocess data
    X_train, X_test, y_train, y_test = preprocessor.preprocess_data()
    
    print("\n=== Feature Names ===")
    print(preprocessor.get_feature_names())
