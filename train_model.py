import pandas as pd
import numpy as np
import os
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

def train_and_evaluate():
    print("Starting model training pipeline...")
    
    # Load dataset
    base_dir = os.path.dirname(__file__)
    data_path = os.path.join(base_dir, "intern_data.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please run generate_data.py first.")
        
    df = pd.read_csv(data_path)
    
    # Define features and target
    num_features = [
        "Attendance_Rate", 
        "Task_Completion_Rate", 
        "Average_Task_Completion_Time", 
        "Missed_Deadlines", 
        "Support_Tickets_Raised", 
        "Feedback_Rating"
    ]
    cat_features = ["Department"]
    target = "Performance_Score"
    
    X = df[num_features + cat_features]
    y = df[target]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_features)
        ]
    )
    
    # Preprocess the data
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    
    # Get feature names after preprocessing
    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_feature_names = list(cat_encoder.get_feature_names_out(cat_features))
    feature_names = num_features + cat_feature_names
    
    # 1. Train Random Forest Regressor
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    rf_model.fit(X_train_proc, y_train)
    rf_pred = rf_model.predict(X_test_proc)
    
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
    rf_r2 = r2_score(y_test, rf_pred)
    
    print("\n--- Random Forest Regressor ---")
    print(f"MAE:  {rf_mae:.4f}")
    print(f"RMSE: {rf_rmse:.4f}")
    print(f"R2:   {rf_r2:.4f}")
    
    # 2. Train XGBoost Regressor
    xgb_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.08, max_depth=5, random_state=42)
    xgb_model.fit(X_train_proc, y_train)
    xgb_pred = xgb_model.predict(X_test_proc)
    
    xgb_mae = mean_absolute_error(y_test, xgb_pred)
    xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
    xgb_r2 = r2_score(y_test, xgb_pred)
    
    print("\n--- XGBoost Regressor ---")
    print(f"MAE:  {xgb_mae:.4f}")
    print(f"RMSE: {xgb_rmse:.4f}")
    print(f"R2:   {xgb_r2:.4f}")
    
    # Select best model
    if xgb_r2 > rf_r2:
        best_model_name = "XGBoost Regressor"
        best_model = xgb_model
        best_pred = xgb_pred
        best_r2 = xgb_r2
        best_mae = xgb_mae
        best_rmse = xgb_rmse
    else:
        best_model_name = "Random Forest Regressor"
        best_model = rf_model
        best_pred = rf_pred
        best_r2 = rf_r2
        best_mae = rf_mae
        best_rmse = rf_rmse
        
    print(f"\nBest Model: {best_model_name} (R2: {best_r2:.4f})")
    
    # Save Preprocessor and Model artifacts
    preprocessor_path = os.path.join(base_dir, "preprocessor.pkl")
    model_path = os.path.join(base_dir, "best_model.pkl")
    
    with open(preprocessor_path, "wb") as f:
        pickle.dump(preprocessor, f)
    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)
        
    print(f"Saved preprocessor to: {preprocessor_path}")
    print(f"Saved best model to: {model_path}")
    
    # Save metadata summary
    metadata = {
        "best_model_name": best_model_name,
        "rf": {"mae": rf_mae, "rmse": rf_rmse, "r2": rf_r2},
        "xgb": {"mae": xgb_mae, "rmse": xgb_rmse, "r2": xgb_r2},
        "features": feature_names,
        "num_features": num_features,
        "cat_features": cat_features
    }
    
    metadata_path = os.path.join(base_dir, "model_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Saved metadata to: {metadata_path}")
    
    # --- Generate Evaluation Plots ---
    sns.set_theme(style="darkgrid")
    
    # 1. Actual vs Predicted Plot
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=best_pred, alpha=0.7, color="#1e3a8a")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.title(f"Actual vs. Predicted Intern Performance ({best_model_name})", fontsize=14, pad=15)
    plt.xlabel("Actual Performance Score", fontsize=12)
    plt.ylabel("Predicted Performance Score", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "actual_vs_predicted.png"), dpi=150)
    plt.close()
    
    # 2. Feature Importances Plot
    if best_model_name == "Random Forest Regressor":
        importances = best_model.feature_importances_
    else: # XGBoost
        importances = best_model.feature_importances_
        
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=feat_imp.values, y=feat_imp.index, hue=feat_imp.index, legend=False, palette="viridis")
    plt.title(f"Feature Importance ({best_model_name})", fontsize=14, pad=15)
    plt.xlabel("Relative Importance Score", fontsize=12)
    plt.ylabel("Features", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "feature_importance.png"), dpi=150)
    plt.close()
    
    print("Plots saved successfully!")

if __name__ == "__main__":
    train_and_evaluate()
