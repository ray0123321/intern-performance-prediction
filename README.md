# Intern Performance Prediction & Analytics System 🎓

An end-to-end Machine Learning project to predict overall intern performance, identify struggling cohorts, and provide actionable development recommendations using regression models (Random Forest and XGBoost) and an interactive Streamlit web dashboard.

---

## 🚀 Features

* **Data Simulation**: Programmatic synthesis of 1,000 realistic intern records across 3 performance profiles (Struggling, Average, and Excelling) with logical attribute correlations (e.g. higher attendance correlating with better task completion rates).
* **Comparative Model Evaluation**: Trains both **Random Forest** and **XGBoost** regression algorithms, evaluates them on test datasets (MAE, RMSE, and $R^2$), and exports the top-performing pipeline.
* **Interactive Dashboard**:
  - **Cohort Analytics**: Visualization of the cohort's score distribution, department averages, feedback ratings, and task completion correlations.
  - **Single Prediction**: Live sliding controls to predict an individual intern's score and class (Excelling, Average, or Struggling) with personalized managerial suggestions.
  - **Batch Prediction**: Cohort drag-and-drop CSV upload processing, prediction output preview, and download export.

---

## 📊 Model Performance Metrics

Our models evaluate predicted performance scores ($0 - 100$) against actual scores. The comparative metrics are:

| Evaluation Metric | Random Forest Regressor | XGBoost Regressor (Selected Model) |
| :--- | :--- | :--- |
| **Mean Absolute Error (MAE)** | 1.8543 | **1.8171** |
| **Root Mean Squared Error (RMSE)** | 2.3739 | **2.2766** |
| **R-squared ($R^2$) Score** | 0.9566 | **0.9601** |

The **XGBoost Regressor** is chosen as the production estimator due to its superior $R^2$ score of **96.01%**.

---

## 🛠️ Repository File Structure

```text
├── .streamlit/
│   └── config.toml               # Custom dark-slate premium theme configs
├── app.py                        # Interactive Streamlit dashboard web application
├── generate_data.py              # Cohort data generation script
├── train_model.py                # Preprocessing and ML modeling training pipeline
├── intern_data.csv               # Synthetic dataset (1,000 interns)
├── best_model.pkl                # Serialized XGBoost regression model
├── preprocessor.pkl              # Preprocessing transformer (scale/one-hot encode)
├── model_metadata.json           # Model validation metrics summary
├── feature_importance.png        # Bar chart showing relative feature importances
├── actual_vs_predicted.png       # Scatter chart comparing test predictions
├── requirements.txt              # Project library dependencies
└── README.md                     # Project documentation (this file)
```

---

## 💻 Installation & Usage

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/intern-performance-prediction.git
cd intern-performance-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
*(Dependencies: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `streamlit`, `matplotlib`, `seaborn`)*

### 3. Generate Data & Train Model (Optional)
The pre-trained model files are included. However, you can regenerate the data and retrain models by running:
```bash
python generate_data.py
python train_model.py
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser to view the interactive application.

---

## 📄 License
Distributed under the MIT License. See `LICENSE` for more information.
