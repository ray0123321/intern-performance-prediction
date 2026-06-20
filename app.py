import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns

# Set page configurations
st.set_page_config(
    page_title="Intern Performance Analytics & Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS injection
st.markdown("""
<style>
    /* Main body background styling */
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
    }
    
    /* Center the title */
    .title-container {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #1e3a8a, #0d9488);
        border-radius: 12px;
        margin-bottom: 2rem;
        border: 1px solid #1e293b;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }
    .title-container h1 {
        color: #ffffff;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    .title-container p {
        color: #cbd5e1;
        font-size: 1.1rem;
        margin: 0;
    }
    
    /* Metric Cards */
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease, border-color 0.2s ease;
        backdrop-filter: blur(10px);
    }
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: #0ea5e9;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #f8fafc;
    }
    .metric-subtext {
        font-size: 0.8rem;
        color: #38bdf8;
        margin-top: 0.25rem;
    }
    
    /* Result Display Cards */
    .result-card {
        padding: 2rem;
        border-radius: 12px;
        border: 1px solid;
        margin-top: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    .result-excelling {
        background: rgba(16, 185, 129, 0.15);
        border-color: #10b981;
        color: #a7f3d0;
    }
    .result-average {
        background: rgba(59, 130, 246, 0.15);
        border-color: #3b82f6;
        color: #bfdbfe;
    }
    .result-struggling {
        background: rgba(239, 68, 68, 0.15);
        border-color: #ef4444;
        color: #fca5a5;
    }
    
    /* Recommendations Box */
    .rec-box {
        background-color: #1e293b;
        border-left: 5px solid #0ea5e9;
        padding: 1.5rem;
        border-radius: 4px 12px 12px 4px;
        margin-top: 1.5rem;
    }
    
    /* Navigation layout spacing */
    div[data-testid="stSidebarNav"] {
        background-color: #1e293b;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load model and pipelines
@st.cache_resource
def load_model_pipeline():
    base_dir = os.path.dirname(__file__)
    model_path = os.path.join(base_dir, "best_model.pkl")
    preprocessor_path = os.path.join(base_dir, "preprocessor.pkl")
    metadata_path = os.path.join(base_dir, "model_metadata.json")
    
    model = None
    preprocessor = None
    metadata = {}
    
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    if os.path.exists(preprocessor_path):
        with open(preprocessor_path, "rb") as f:
            preprocessor = pickle.load(f)
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
            
    return model, preprocessor, metadata

# Helper function to load training data for dashboard metrics
@st.cache_data
def load_data():
    base_dir = os.path.dirname(__file__)
    data_path = os.path.join(base_dir, "intern_data.csv")
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return None

# Load resources
model, preprocessor, metadata = load_model_pipeline()
df_interns = load_data()

# App Header
st.markdown("""
<div class="title-container">
    <h1>🎓 Intern Performance Prediction System</h1>
    <p>Predicting outcomes, identifying struggle areas, and guiding intern development with Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# Check if model is loaded successfully
if model is None or preprocessor is None:
    st.error("🚨 Model files could not be loaded. Please ensure you have run `train_model.py` to train the models.")
    st.stop()

# Sidebar Navigation
st.sidebar.image("https://images.unsplash.com/photo-1516321318423-f06f85e504b3?w=500&auto=format&fit=crop&q=60&ixlib=rb-4.0.3", use_container_width=True)
st.sidebar.markdown("<h2 style='text-align: center; color: #38bdf8;'>Nav Menu</h2>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "Select Action", 
    ["📊 Performance Dashboard", "👤 Single Intern Predictor", "📁 Batch Predictor"]
)

# ----------------- PAGE 1: DASHBOARD -----------------
if page == "📊 Performance Dashboard":
    st.subheader("Cohort Metrics & Model Dashboard")
    
    if df_interns is not None:
        # Calculate stats
        total_interns = len(df_interns)
        avg_attendance = df_interns["Attendance_Rate"].mean() * 100
        avg_feedback = df_interns["Feedback_Rating"].mean()
        
        struggling_pct = (df_interns["Performance_Category"] == "Struggling").mean() * 100
        average_pct = (df_interns["Performance_Category"] == "Average").mean() * 100
        excelling_pct = (df_interns["Performance_Category"] == "Excelling").mean() * 100
        
        # Display KPI cards
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Total Cohort</div>
                <div class="metric-value">{total_interns}</div>
                <div class="metric-subtext">Active Interns</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Avg Attendance</div>
                <div class="metric-value">{avg_attendance:.1f}%</div>
                <div class="metric-subtext">Target: >85%</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Avg Feedback</div>
                <div class="metric-value">{avg_feedback:.2f}/5</div>
                <div class="metric-subtext">Scale: 1.0 - 5.0</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Struggling</div>
                <div class="metric-value" style="color: #ef4444;">{struggling_pct:.1f}%</div>
                <div class="metric-subtext">Score < 50</div>
            </div>
            """, unsafe_allow_html=True)
        with col5:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Excelling</div>
                <div class="metric-value" style="color: #10b981;">{excelling_pct:.1f}%</div>
                <div class="metric-subtext">Score > 80</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Plotly-like visual charts using Matplotlib/Seaborn custom styled
        chart_col1, chart_col2 = st.columns(2)
        
        # Style matplotlib for dark theme compatibility
        plt.style.use("dark_background")
        fig_color = "#0f172a"
        card_color = "#1e293b"
        
        with chart_col1:
            st.markdown("<div class='metric-card'><b>Cohort Performance Score Distribution</b>", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            fig.patch.set_facecolor(fig_color)
            ax.set_facecolor(card_color)
            
            sns.histplot(df_interns["Performance_Score"], kde=True, color="#38bdf8", ax=ax, edgecolor="#334155")
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color('#475569')
            ax.spines['bottom'].set_color('#475569')
            ax.set_xlabel("Performance Score", color="#94a3b8")
            ax.set_ylabel("Count of Interns", color="#94a3b8")
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with chart_col2:
            st.markdown("<div class='metric-card'><b>Department-wise Average Performance</b>", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            fig.patch.set_facecolor(fig_color)
            ax.set_facecolor(card_color)
            
            dept_perf = df_interns.groupby("Department")["Performance_Score"].mean().reset_index().sort_values(by="Performance_Score", ascending=True)
            
            sns.barplot(
                data=dept_perf, 
                x="Performance_Score", 
                y="Department", 
                palette="mako", 
                ax=ax,
                hue="Department",
                legend=False
            )
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color('#475569')
            ax.spines['bottom'].set_color('#475569')
            ax.set_xlabel("Average Performance Score", color="#94a3b8")
            ax.set_ylabel("Department", color="#94a3b8")
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Second row of charts: Relationships
        rel_col1, rel_col2 = st.columns(2)
        
        with rel_col1:
            st.markdown("<div class='metric-card'><b>Supervisor Feedback vs Performance Score</b>", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            fig.patch.set_facecolor(fig_color)
            ax.set_facecolor(card_color)
            
            sns.scatterplot(
                data=df_interns, 
                x="Feedback_Rating", 
                y="Performance_Score", 
                hue="Performance_Category", 
                palette={"Struggling": "#ef4444", "Average": "#3b82f6", "Excelling": "#10b981"},
                alpha=0.6, 
                ax=ax
            )
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color('#475569')
            ax.spines['bottom'].set_color('#475569')
            ax.set_xlabel("Feedback Rating (1.0 - 5.0)", color="#94a3b8")
            ax.set_ylabel("Performance Score", color="#94a3b8")
            ax.legend(facecolor=card_color, edgecolor="#475569")
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with rel_col2:
            st.markdown("<div class='metric-card'><b>Task Completion Rate vs Performance Score</b>", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            fig.patch.set_facecolor(fig_color)
            ax.set_facecolor(card_color)
            
            sns.scatterplot(
                data=df_interns, 
                x="Task_Completion_Rate", 
                y="Performance_Score", 
                hue="Performance_Category",
                palette={"Struggling": "#ef4444", "Average": "#3b82f6", "Excelling": "#10b981"},
                alpha=0.6, 
                ax=ax
            )
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color('#475569')
            ax.spines['bottom'].set_color('#475569')
            ax.set_xlabel("Task Completion Rate (0.0 - 1.0)", color="#94a3b8")
            ax.set_ylabel("Performance Score", color="#94a3b8")
            ax.legend(facecolor=card_color, edgecolor="#475569")
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)
            
    else:
        st.info("No cohort records found. Please generate the data first.")
        
    st.markdown("<hr style='border-color: #334155;'>", unsafe_allow_html=True)
    st.subheader("Model Performance & Feature Importance")
    
    col_model1, col_model2 = st.columns(2)
    with col_model1:
        st.markdown(f"""
        <div class="metric-card" style="text-align: left; height: 100%;">
            <h4 style="color: #38bdf8; margin-top:0;">Model Optimization</h4>
            <p>We trained two separate machine-learning regression estimators (<b>Random Forest Regressor</b> and <b>XGBoost Regressor</b>) on the cohort data.</p>
            <p><b>Selected Production Model:</b> <span style="color: #10b981; font-weight: bold;">{metadata.get('best_model_name', 'XGBoost Regressor')}</span></p>
            <table style="width: 100%; border-collapse: collapse; margin-top: 15px; color: #cbd5e1;">
                <thead>
                    <tr style="border-bottom: 2px solid #334155; text-align: left;">
                        <th style="padding: 8px;">Model Name</th>
                        <th style="padding: 8px;">MAE</th>
                        <th style="padding: 8px;">RMSE</th>
                        <th style="padding: 8px;">R² Score</th>
                    </tr>
                </thead>
                <tbody>
                    <tr style="border-bottom: 1px solid #334155;">
                        <td style="padding: 8px;">Random Forest</td>
                        <td style="padding: 8px;">{metadata.get('rf', {}).get('mae', 0.0):.4f}</td>
                        <td style="padding: 8px;">{metadata.get('rf', {}).get('rmse', 0.0):.4f}</td>
                        <td style="padding: 8px;">{metadata.get('rf', {}).get('r2', 0.0):.4f}</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #334155; font-weight: bold; color:#10b981;">
                        <td style="padding: 8px;">XGBoost (Prod)</td>
                        <td style="padding: 8px;">{metadata.get('xgb', {}).get('mae', 0.0):.4f}</td>
                        <td style="padding: 8px;">{metadata.get('xgb', {}).get('rmse', 0.0):.4f}</td>
                        <td style="padding: 8px;">{metadata.get('xgb', {}).get('r2', 0.0):.4f}</td>
                    </tr>
                </tbody>
            </table>
            <p style="font-size: 0.85rem; color: #94a3b8; margin-top: 15px;">
                * R² score shows that the model explains <b>{metadata.get('xgb', {}).get('r2', 0.0)*100:.1f}%</b> of the variance in intern performance.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_model2:
        # Load and show feature importance chart
        base_dir = os.path.dirname(__file__)
        feat_imp_path = os.path.join(base_dir, "feature_importance.png")
        if os.path.exists(feat_imp_path):
            st.image(feat_imp_path, caption="Feature Importance Chart", use_container_width=True)
        else:
            st.info("Feature importance plot not generated yet.")

# ----------------- PAGE 2: SINGLE INTERN PREDICTOR -----------------
elif page == "👤 Single Intern Predictor":
    st.subheader("Predict Intern Performance & Recommendations")
    st.markdown("Use this interactive form to predict whether an individual intern will excel, perform average, or struggle, based on key behavioral and completion metrics.")
    
    # Form layout
    with st.form("single_intern_form"):
        col_form1, col_form2 = st.columns(2)
        
        with col_form1:
            name = st.text_input("Intern Name", value="Jane Doe")
            dept = st.selectbox("Department", ["Software Engineering", "Data Science", "Marketing", "Product Management", "Design"])
            attendance = st.slider("Attendance Rate (%)", min_value=50.0, max_value=100.0, value=90.0, step=0.5) / 100.0
            task_completion = st.slider("Task Completion Rate (%)", min_value=20.0, max_value=100.0, value=80.0, step=0.5) / 100.0
            
        with col_form2:
            avg_time = st.slider("Avg Task Completion Time (Hours)", min_value=4.0, max_value=60.0, value=22.0, step=0.5)
            missed_deadlines = st.slider("Number of Missed Deadlines", min_value=0, max_value=15, value=2, step=1)
            feedback = st.slider("Supervisor Feedback Rating (1.0 - 5.0)", min_value=1.0, max_value=5.0, value=3.8, step=0.1)
            tickets = st.slider("Support Tickets/Questions Raised", min_value=0, max_value=25, value=6, step=1)
            
        submit_btn = st.form_submit_button("Predict Performance")
        
    if submit_btn:
        # Preprocessing input
        input_dict = {
            "Department": [dept],
            "Attendance_Rate": [attendance],
            "Task_Completion_Rate": [task_completion],
            "Average_Task_Completion_Time": [avg_time],
            "Missed_Deadlines": [missed_deadlines],
            "Support_Tickets_Raised": [tickets],
            "Feedback_Rating": [feedback]
        }
        input_df = pd.DataFrame(input_dict)
        
        # Apply transformation pipeline
        processed_input = preprocessor.transform(input_df)
        
        # Run prediction
        predicted_score = model.predict(processed_input)[0]
        predicted_score = np.clip(predicted_score, 0.0, 100.0)
        
        # Classify
        if predicted_score < 50.0:
            status = "Struggling"
            style_class = "result-card result-struggling"
            color = "#ef4444"
        elif predicted_score <= 80.0:
            status = "Average"
            style_class = "result-card result-average"
            color = "#3b82f6"
        else:
            status = "Excelling"
            style_class = "result-card result-excelling"
            color = "#10b981"
            
        # Display Result Card
        st.markdown(f"""
        <div class="{style_class}">
            <h2 style="margin: 0; color: {color};">Prediction Result for {name}</h2>
            <div style="font-size: 3rem; font-weight: bold; margin: 15px 0;">{predicted_score:.2f}%</div>
            <div style="font-size: 1.5rem; font-weight: bold; text-transform: uppercase;">Status: {status}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Actionable recommendations
        st.markdown("<h3 style='margin-top: 2rem;'>🎯 Actionable Manager Insights & Recommendations</h3>", unsafe_allow_html=True)
        
        recs = []
        if attendance < 0.85:
            recs.append(f"⚠️ <b>Low Attendance Check-in ({attendance*100:.1f}%):</b> Engage with the intern to understand if they face scheduling conflicts, wellness/personal issues, or transit difficulties. Consider flexible remote options.")
        if task_completion < 0.65:
            recs.append(f"⚠️ <b>Low Task Completion Rate ({task_completion*100:.1f}%):</b> The intern is completing fewer tasks on time. Assess if workload is too heavy or if they lack required foundational skills.")
        if avg_time > 30.0:
            recs.append(f"⏰ <b>Task Scope & Guidance (Avg Time: {avg_time} hrs):</b> Long completion times point to difficulty scope-estimating or getting 'stuck' in coding/scoping loops. Match the intern with a senior buddy to pair program or review tickets daily.")
        if missed_deadlines > 4:
            recs.append(f"🚨 <b>Missed Deadlines ({missed_deadlines}):</b> The intern has missed {missed_deadlines} commitments. Implement a stricter milestone plan and request they report end-of-day progress reviews.")
        if feedback < 3.2:
            recs.append(f"📋 <b>Feedback Realignment (Rating: {feedback}/5):</b> Feedback scores indicate sub-optimal work quality. Organize a feedback sync to clarify objectives and establish a concrete performance recovery outline.")
            
        if status == "Excelling":
            recs.append(f"🌟 <b>High Performance Career Pathing:</b> {name} is performing exceptionally well. Provide advanced stretch assignments, discuss transition paths to full-time hiring post-graduation, or encourage them to lead workshops for peers.")
        elif not recs:
            recs.append(f"✅ <b>Steady Support:</b> {name} is performing on-track. Continue standard supervision and weekly feedback reviews to ensure they meet their internship learning targets.")
            
        # Display recommendations
        st.markdown("<div class='rec-box'>", unsafe_allow_html=True)
        for rec in recs:
            st.markdown(f"<p style='margin-bottom: 10px;'>{rec}</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ----------------- PAGE 3: BATCH PREDICTOR -----------------
elif page == "📁 Batch Predictor":
    st.subheader("Cohort Batch Predictions via CSV Upload")
    st.markdown("Upload a CSV file containing records for a full cohort of interns to batch run predictions and categorize them simultaneously.")
    
    # Columns expected check
    expected_cols = [
        "Name", "Department", "Attendance_Rate", "Task_Completion_Rate", 
        "Average_Task_Completion_Time", "Missed_Deadlines", "Support_Tickets_Raised", 
        "Feedback_Rating"
    ]
    
    # Template Generation
    template_df = pd.DataFrame([
        {
            "Name": "Alex Rivera",
            "Department": "Software Engineering",
            "Attendance_Rate": 0.92,
            "Task_Completion_Rate": 0.81,
            "Average_Task_Completion_Time": 24.5,
            "Missed_Deadlines": 2,
            "Support_Tickets_Raised": 8,
            "Feedback_Rating": 4.1
        },
        {
            "Name": "Sarah Connor",
            "Department": "Design",
            "Attendance_Rate": 0.74,
            "Task_Completion_Rate": 0.45,
            "Average_Task_Completion_Time": 32.0,
            "Missed_Deadlines": 6,
            "Support_Tickets_Raised": 3,
            "Feedback_Rating": 2.4
        }
    ])
    
    # Show Column details and CSV Download template
    col_batch1, col_batch2 = st.columns([2, 1])
    
    with col_batch1:
        st.info(f"**Instructions:** The uploaded CSV should contain these columns: `{', '.join(expected_cols)}`.")
    with col_batch2:
        template_csv = template_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="⬇️ Download CSV Template",
            data=template_csv,
            file_name="intern_prediction_template.csv",
            mime="text/csv"
        )
        
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    
    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            
            # Verify columns
            missing_cols = [col for col in expected_cols if col not in input_df.columns]
            
            if missing_cols:
                st.error(f"❌ The following required columns are missing from the uploaded file: `{', '.join(missing_cols)}`.")
            else:
                with st.spinner("Processing batch predictions..."):
                    # Process prediction
                    features_df = input_df[expected_cols[1:]] # exclude name for model processing
                    
                    processed_features = preprocessor.transform(features_df)
                    predicted_scores = model.predict(processed_features)
                    predicted_scores = np.clip(predicted_scores, 0.0, 100.0)
                    
                    # Add outputs to dataframe
                    output_df = input_df.copy()
                    output_df["Predicted_Score"] = np.round(predicted_scores, 2)
                    
                    categories = []
                    for score in predicted_scores:
                        if score < 50.0:
                            categories.append("Struggling")
                        elif score <= 80.0:
                            categories.append("Average")
                        else:
                            categories.append("Excelling")
                    output_df["Predicted_Category"] = categories
                    
                    # Display metrics summary of prediction
                    total_pred = len(output_df)
                    num_excel = sum(np.array(categories) == "Excelling")
                    num_struggle = sum(np.array(categories) == "Struggling")
                    num_avg = sum(np.array(categories) == "Average")
                    
                    st.success("🎉 Batch predictions compiled successfully!")
                    
                    col_res1, col_res2, col_res3, col_res4 = st.columns(4)
                    with col_res1:
                        st.metric("Total Processed", total_pred)
                    with col_res2:
                        st.metric("Excelling Cohort", f"{num_excel} ({num_excel/total_pred*100:.1f}%)")
                    with col_res3:
                        st.metric("Average Cohort", f"{num_avg} ({num_avg/total_pred*100:.1f}%)")
                    with col_res4:
                        st.metric("Struggling Cohort", f"{num_struggle} ({num_struggle/total_pred*100:.1f}%)", delta=int(num_struggle), delta_color="inverse")
                        
                    # Display table
                    st.subheader("Prediction Results Preview")
                    st.dataframe(
                        output_df.style.background_gradient(subset=["Predicted_Score"], cmap="viridis"),
                        use_container_width=True
                    )
                    
                    # Export predicted cohort
                    predicted_csv = output_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="💾 Download Predicted Results",
                        data=predicted_csv,
                        file_name="intern_performance_predictions.csv",
                        mime="text/csv",
                        type="primary"
                    )
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
