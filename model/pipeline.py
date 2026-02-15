"""
Telco Customer Churn - ML Pipeline
MTech Machine Learning Project

This file has the complete pipeline for preprocessing the raw data,
training 6 classification models, and evaluating them.
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score, 
                             recall_score, f1_score, matthews_corrcoef,
                             confusion_matrix, classification_report)
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# DATA PREPROCESSING
# ============================================================

class DataPreprocessor:
    """
    Handles all the data cleaning and preprocessing steps
    for the Telco churn dataset.
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.categorical_columns = []
        # these columns have 'No internet service' which we need to fix
        self.internet_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                              'TechSupport', 'StreamingTV', 'StreamingMovies']
    
    def load_raw_data(self, filepath='Dataset/Telco_customer_churn.csv'):
        df = pd.read_csv(filepath)
        return df
    
    def handle_missing_values(self, df):
        # TotalCharges has some blank spaces instead of actual values
        # these are mostly new customers with tenure=0
        df['TotalCharges'] = df['TotalCharges'].replace(' ', np.nan)
        df['TotalCharges'] = df['TotalCharges'].replace('', np.nan)
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        
        # for missing TotalCharges, fill with MonthlyCharges as a reasonable estimate
        mask = df['TotalCharges'].isnull()
        df.loc[mask, 'TotalCharges'] = df.loc[mask, 'MonthlyCharges']
        
        return df
    
    def remove_duplicates(self, df):
        df = df.drop_duplicates()
        return df
    
    def fix_data_types(self, df):
        # SeniorCitizen is 0/1 but its actually a categorical variable
        df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
        
        df['tenure'] = df['tenure'].astype(int)
        df['MonthlyCharges'] = df['MonthlyCharges'].astype(float)
        df['TotalCharges'] = df['TotalCharges'].astype(float)
        
        return df
    
    def strip_whitespace(self, df):
        # some values had trailing spaces which was causing issues
        categorical_cols = df.select_dtypes(include='object').columns.tolist()
        for col in categorical_cols:
            df[col] = df[col].str.strip()
        return df
    
    def standardize_service_values(self, df):
        # 'No internet service' and 'No phone service' are basically same as 'No'
        # so replacing them to keep things cleaner
        for col in self.internet_cols:
            if col in df.columns:
                df[col] = df[col].replace('No internet service', 'No')
        
        if 'MultipleLines' in df.columns:
            df['MultipleLines'] = df['MultipleLines'].replace('No phone service', 'No')
        
        return df
    
    def encode_categorical(self, df, fit=True):
        """Label encode all categorical columns"""
        df_encoded = df.copy()
        
        # customerID is just an identifier, not useful for modeling
        if 'customerID' in df_encoded.columns:
            df_encoded = df_encoded.drop('customerID', axis=1)
        
        cat_cols = df_encoded.select_dtypes(include='object').columns.tolist()
        self.categorical_columns = cat_cols
        
        for col in cat_cols:
            if fit:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    unique_vals = df_encoded[col].unique()
                    unseen = set(unique_vals) - set(le.classes_)
                    if unseen:
                        # handle any new categories that weren't in training data
                        le.classes_ = np.append(le.classes_, list(unseen))
                    df_encoded[col] = le.transform(df_encoded[col].astype(str))
        
        return df_encoded
    
    def preprocess(self, df=None, filepath='Dataset/Telco_customer_churn.csv', fit=True):
        """Run the full preprocessing pipeline"""
        if df is None:
            df = self.load_raw_data(filepath)
        
        # apply all cleaning steps one by one
        df = self.handle_missing_values(df)
        df = self.remove_duplicates(df)
        df = self.fix_data_types(df)
        df = self.strip_whitespace(df)
        df = self.standardize_service_values(df)
        
        df_cleaned = df.copy()  # keep a copy before encoding
        df_encoded = self.encode_categorical(df, fit=fit)
        
        return df_cleaned, df_encoded
    
    def preprocess_new_data(self, df):
        """For preprocessing new/unseen data using the already fitted encoders"""
        df = self.handle_missing_values(df)
        df = self.fix_data_types(df)
        df = self.strip_whitespace(df)
        df = self.standardize_service_values(df)
        df_encoded = self.encode_categorical(df, fit=False)
        return df_encoded


# ============================================================
# MAIN PIPELINE CLASS
# ============================================================

class ChurnPredictionPipeline:
    """
    This class ties everything together - preprocessing, model training,
    prediction and evaluation. Used by the Streamlit app.
    """
    
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        
        # all 6 models we are comparing
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
            'K-Nearest Neighbor': KNeighborsClassifier(n_neighbors=5, weights='distance'),
            'Naive Bayes (Gaussian)': GaussianNB(),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'XGBoost': XGBClassifier(n_estimators=100, random_state=42, 
                                     use_label_encoder=False, eval_metric='logloss')
        }
        
        # some models need feature scaling, some don't
        # tree based models like DT, RF, XGBoost don't need scaling
        self.needs_scaling = {
            'Logistic Regression': True,
            'Decision Tree': False,
            'K-Nearest Neighbor': True,
            'Naive Bayes (Gaussian)': True,
            'Random Forest': False,
            'XGBoost': False
        }
        
        self.scaler = StandardScaler()
        self.trained_models = {}
        
        # will be set after prepare_data() is called
        self.X_train = None
        self.X_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.df_cleaned = None
        self.df_encoded = None
    
    def load_and_preprocess_data(self, filepath='Dataset/Telco_customer_churn.csv'):
        """Load raw CSV and run preprocessing"""
        if filepath.endswith('_encoded.csv'):
            # if using the pre-encoded file, skip preprocessing
            self.df_encoded = pd.read_csv(filepath)
            return self.df_encoded
        
        # otherwise run full preprocessing
        self.df_cleaned, self.df_encoded = self.preprocessor.preprocess(filepath=filepath)
        return self.df_encoded
    
    def prepare_data(self, df=None, target='Churn', test_size=0.2, random_state=42):
        """Train-test split with 80-20 ratio"""
        if df is None:
            df = self.df_encoded
        
        X = df.drop(target, axis=1)
        y = df[target]
        self.feature_names = X.columns.tolist()
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # scaling for models that need it (LR, KNN, NB)
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_model(self, model_name):
        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}")
        
        model = self.models[model_name]
        
        if self.needs_scaling[model_name]:
            model.fit(self.X_train_scaled, self.y_train)
        else:
            model.fit(self.X_train, self.y_train)
        
        self.trained_models[model_name] = model
        return model
    
    def train_all_models(self):
        """Train all 6 models"""
        for name in self.models:
            self.train_model(name)
        return self.trained_models
    
    def predict(self, model_name, X_data=None):
        if model_name not in self.trained_models:
            self.train_model(model_name)
        
        model = self.trained_models[model_name]
        
        if X_data is None:
            X_data = self.X_test_scaled if self.needs_scaling[model_name] else self.X_test
        else:
            if self.needs_scaling[model_name]:
                X_data = self.scaler.transform(X_data)
        
        y_pred = model.predict(X_data)
        y_proba = model.predict_proba(X_data)[:, 1]
        
        return y_pred, y_proba
    
    def evaluate_model(self, model_name, X_data=None, y_true=None):
        """Get all 6 metrics + confusion matrix + classification report"""
        y_pred, y_proba = self.predict(model_name, X_data)
        
        if y_true is None:
            y_true = self.y_test
        
        metrics = {
            'Accuracy': accuracy_score(y_true, y_pred),
            'AUC Score': roc_auc_score(y_true, y_proba),
            'Precision': precision_score(y_true, y_pred),
            'Recall': recall_score(y_true, y_pred),
            'F1 Score': f1_score(y_true, y_pred),
            'MCC Score': matthews_corrcoef(y_true, y_pred)
        }
        
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred, output_dict=True)
        
        return metrics, cm, report, y_pred, y_proba
    
    def evaluate_all_models(self):
        """Compare all models side by side"""
        results = []
        for name in self.models:
            metrics, _, _, _, _ = self.evaluate_model(name)
            metrics['Model'] = name
            results.append(metrics)
        
        results_df = pd.DataFrame(results)
        results_df = results_df[['Model', 'Accuracy', 'AUC Score', 'Precision', 
                                  'Recall', 'F1 Score', 'MCC Score']]
        return results_df
    
    def get_feature_importance(self, model_name):
        """Get feature importances (works for tree models and logistic regression)"""
        if model_name not in self.trained_models:
            return None
        
        model = self.trained_models[model_name]
        
        # tree based models have feature_importances_
        if hasattr(model, 'feature_importances_'):
            imp = pd.DataFrame({
                'Feature': self.feature_names,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            return imp
        # logistic regression has coefficients
        elif hasattr(model, 'coef_'):
            imp = pd.DataFrame({
                'Feature': self.feature_names,
                'Importance': np.abs(model.coef_[0])
            }).sort_values('Importance', ascending=False)
            return imp
        
        return None
    
    def get_preprocessing_summary(self):
        """Summary of what preprocessing was done (for the app UI)"""
        return {
            'steps': [
                '1. Handle missing values in TotalCharges (filled with MonthlyCharges)',
                '2. Remove duplicate rows',
                '3. Convert SeniorCitizen from 0/1 to No/Yes',
                '4. Fix data types (tenure: int, charges: float)',
                '5. Strip whitespace from categorical columns',
                '6. Standardize service values (No internet service -> No)',
                '7. Label encode all categorical columns'
            ],
            'original_shape': self.df_cleaned.shape if self.df_cleaned is not None else None,
            'encoded_shape': self.df_encoded.shape if self.df_encoded is not None else None,
            'categorical_columns': self.preprocessor.categorical_columns,
            'label_encoders': list(self.preprocessor.label_encoders.keys())
        }
    
    def save_models(self, directory='saved_models'):
        """Save trained models to disk using pickle"""
        os.makedirs(directory, exist_ok=True)
        
        for name, model in self.trained_models.items():
            fname = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
            with open(f"{directory}/{fname}.pkl", 'wb') as f:
                pickle.dump(model, f)
        
        # also save the scaler and preprocessor so we can use them later
        with open(f"{directory}/scaler.pkl", 'wb') as f:
            pickle.dump(self.scaler, f)
        
        with open(f"{directory}/preprocessor.pkl", 'wb') as f:
            pickle.dump(self.preprocessor, f)
        
        print(f"All models saved to {directory}/")
    
    def load_models(self, directory='saved_models'):
        """Load previously saved models"""
        for name in self.models:
            fname = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
            path = f"{directory}/{fname}.pkl"
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    self.trained_models[name] = pickle.load(f)
        
        if os.path.exists(f"{directory}/scaler.pkl"):
            with open(f"{directory}/scaler.pkl", 'rb') as f:
                self.scaler = pickle.load(f)
        
        if os.path.exists(f"{directory}/preprocessor.pkl"):
            with open(f"{directory}/preprocessor.pkl", 'rb') as f:
                self.preprocessor = pickle.load(f)
        
        return self.trained_models


# ============================================================
# RUN STANDALONE
# ============================================================

def main():
    print("=" * 60)
    print("Telco Customer Churn - ML Pipeline")
    print("=" * 60)
    
    pipeline = ChurnPredictionPipeline()
    
    # step 1: load and preprocess
    print("\nLoading and preprocessing raw data...")
    pipeline.load_and_preprocess_data('Dataset/Telco_customer_churn.csv')
    
    summary = pipeline.get_preprocessing_summary()
    print("\nPreprocessing steps:")
    for step in summary['steps']:
        print(f"  {step}")
    print(f"\nOriginal shape: {summary['original_shape']}")
    print(f"Encoded shape:  {summary['encoded_shape']}")
    
    # step 2: train-test split
    print("\nSplitting data (80-20)...")
    pipeline.prepare_data()
    
    # step 3: train models
    print("Training all 6 models...")
    pipeline.train_all_models()
    
    # step 4: evaluate
    print("\n" + "=" * 60)
    print("MODEL COMPARISON RESULTS")
    print("=" * 60)
    results = pipeline.evaluate_all_models()
    print(results.to_string(index=False))
    
    # save models for later use
    pipeline.save_models()
    
    return pipeline, results


if __name__ == "__main__":
    pipeline, results = main()
