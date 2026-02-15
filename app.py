"""
Telco Customer Churn Prediction - Streamlit Web App
MTech ML Project

Streamlit app for training and comparing 6 classification models
on the Telco Customer Churn dataset. Includes data preprocessing,
model evaluation, comparison charts, and prediction on new data.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# need this so we can import from the model folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.pipeline import ChurnPredictionPipeline


# --- Page Config ---
st.set_page_config(
    page_title="Churn Prediction App",
    page_icon="�",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f3460 0%, #16213e 100%);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        margin: 10px 0;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        color: white;
        text-align: center;
    }
    .metric-label {
        font-size: 1rem;
        color: rgba(255, 255, 255, 0.8);
        text-align: center;
        margin-top: 5px;
    }
    
    .main-header {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea, #764ba2, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 20px 0;
    }
    .sub-header {
        font-size: 1.3rem;
        color: #a8b2d1;
        text-align: center;
        margin-bottom: 30px;
    }
    
    .info-box {
        background: rgba(102, 126, 234, 0.1);
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }
    .success-box {
        background: rgba(46, 213, 115, 0.1);
        border-left: 4px solid #2ed573;
        padding: 15px;
        border-radius: 5px;
    }
    .warning-box {
        background: rgba(255, 165, 2, 0.1);
        border-left: 4px solid #ffa502;
        padding: 15px;
        border-radius: 5px;
    }
    
    .preprocess-step {
        background: rgba(102, 126, 234, 0.1);
        border-left: 4px solid #667eea;
        padding: 10px 15px;
        margin: 8px 0;
        border-radius: 0 8px 8px 0;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 10px 30px;
        font-weight: 600;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
    }
</style>
""", unsafe_allow_html=True)


# --- Cache the pipeline so it doesn't retrain every time ---
@st.cache_resource
def initialize_pipeline():
    pipeline = ChurnPredictionPipeline()
    pipeline.load_and_preprocess_data('Dataset/Telco_customer_churn.csv')
    pipeline.prepare_data()
    pipeline.train_all_models()
    return pipeline


# --- Helper functions for charts ---

def make_metric_card(value, label, color="linear-gradient(135deg, #667eea 0%, #764ba2 100%)"):
    """Returns HTML for a metric display card"""
    return f"""
    <div style="background: {color}; padding: 20px; border-radius: 15px; 
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3); text-align: center;">
        <div style="font-size: 2.2rem; font-weight: bold; color: white;">{value}</div>
        <div style="font-size: 0.9rem; color: rgba(255, 255, 255, 0.8); margin-top: 5px;">{label}</div>
    </div>
    """


def plot_confusion_matrix(cm, title="Confusion Matrix"):
    labels = ['Not Churned (0)', 'Churned (1)']
    
    fig = go.Figure(data=go.Heatmap(
        z=cm, x=labels, y=labels,
        colorscale='RdYlBu_r',
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 20, "color": "white"},
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
    ))
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=20, color='white')),
        xaxis_title="Predicted", yaxis_title="Actual",
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        width=500, height=450
    )
    return fig


def plot_metrics_radar(metrics):
    categories = list(metrics.keys())
    values = list(metrics.values())
    # close the polygon
    values.append(values[0])
    categories.append(categories[0])
    
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values, theta=categories,
        fill='toself',
        fillcolor='rgba(102, 126, 234, 0.3)',
        line=dict(color='#667eea', width=2),
        marker=dict(size=8, color='#764ba2')
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1],
                          tickfont=dict(color='white'),
                          gridcolor='rgba(255,255,255,0.2)'),
            angularaxis=dict(tickfont=dict(color='white', size=12),
                           gridcolor='rgba(255,255,255,0.2)'),
            bgcolor='rgba(0,0,0,0)'
        ),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'), showlegend=False, height=400
    )
    return fig


def plot_model_comparison(results_df):
    """Bar chart comparing all models on key metrics"""
    fig = go.Figure()
    
    colors = ['#667eea', '#764ba2', '#f093fb']
    
    for i, metric in enumerate(['Accuracy', 'AUC Score', 'F1 Score']):
        fig.add_trace(go.Bar(
            name=metric,
            x=results_df['Model'], y=results_df[metric],
            marker_color=colors[i],
            text=results_df[metric].round(3),
            textposition='outside'
        ))
    
    fig.update_layout(
        title=dict(text="Model Performance Comparison", font=dict(size=20, color='white')),
        barmode='group',
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        xaxis=dict(tickangle=-45, gridcolor='rgba(255,255,255,0.1)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.1)', range=[0, 1.1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=500
    )
    return fig


def plot_feature_importance(importance_df, top_n=10):
    df = importance_df.head(top_n).sort_values('Importance')
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df['Importance'], y=df['Feature'],
        orientation='h',
        marker=dict(color=df['Importance'], colorscale='Viridis',
                   showscale=True, colorbar=dict(title="Importance"))
    ))
    
    fig.update_layout(
        title=dict(text=f"Top {top_n} Feature Importance", font=dict(size=18, color='white')),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        xaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
        height=400
    )
    return fig


# ============================
# MAIN APP
# ============================

def main():
    # Header
    st.markdown('<h1 class="main-header">Customer Churn Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">ML Application with Complete Data Pipeline</p>', unsafe_allow_html=True)
    
    # load and train everything (cached so it only runs once)
    with st.spinner("Running ML Pipeline (Loading -> Preprocessing -> Training)..."):
        pipeline = initialize_pipeline()
    
    # ---- Sidebar ----
    with st.sidebar:
        st.markdown("## Control Panel")
        st.markdown("---")
        
        st.markdown("### Model Selection")
        selected_model = st.selectbox(
            "Choose a classifier:",
            list(pipeline.models.keys()),
            index=0
        )
        
        st.markdown("---")
        
        st.markdown("### Upload Test Data")
        uploaded_file = st.file_uploader(
            "Upload CSV file",
            type=['csv'],
            help="Upload your test dataset in CSV format"
        )
        
        st.markdown("---")
        
        st.markdown("### About")
        st.info("""
        This app compares 6 classification models:
        - Logistic Regression
        - Decision Tree
        - K-Nearest Neighbor
        - Naive Bayes
        - Random Forest
        - XGBoost
        """)
    
    # ---- Tabs ----
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Preprocessing", "Model Evaluation", "Model Comparison", 
        "Predictions", "Data Explorer"
    ])
    
    # --- Tab 1: Preprocessing ---
    with tab1:
        st.markdown("## Data Preprocessing Pipeline")
        st.markdown("All preprocessing steps are applied automatically when the app loads.")
        
        summary = pipeline.get_preprocessing_summary()
        
        st.markdown("### Preprocessing Steps Applied")
        for step in summary['steps']:
            st.markdown(f"""
            <div class="preprocess-step">
                <span style="color: #2ed573;">✓</span> {step}
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # show before and after
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Before Preprocessing")
            if pipeline.df_cleaned is not None:
                st.metric("Rows", f"{pipeline.df_cleaned.shape[0]:,}")
                st.metric("Columns", pipeline.df_cleaned.shape[1])
                st.dataframe(pipeline.df_cleaned.head(5), use_container_width=True)
        
        with col2:
            st.markdown("### After Preprocessing")
            if pipeline.df_encoded is not None:
                st.metric("Rows", f"{pipeline.df_encoded.shape[0]:,}")
                st.metric("Columns", pipeline.df_encoded.shape[1])
                st.dataframe(pipeline.df_encoded.head(5), use_container_width=True)
        
        st.markdown("---")
        
        # show which columns were encoded
        st.markdown("### Label Encoded Columns")
        if summary['label_encoders']:
            cols = st.columns(4)
            for i, col_name in enumerate(summary['label_encoders']):
                with cols[i % 4]:
                    st.markdown(f"""
                    <div style="background: rgba(118, 75, 162, 0.2); padding: 8px 12px; 
                                border-radius: 20px; text-align: center; margin: 5px 0;">
                        {col_name}
                    </div>
                    """, unsafe_allow_html=True)
    
    # --- Tab 2: Model Evaluation ---
    with tab2:
        st.markdown("## Model Evaluation")
        st.markdown(f"**Selected Model:** `{selected_model}`")
        
        metrics, cm, report, y_pred, y_pred_proba = pipeline.evaluate_model(selected_model)
        
        # metric cards in a row
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        
        card_colors = [
            "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
            "linear-gradient(135deg, #11998e 0%, #38ef7d 100%)",
            "linear-gradient(135deg, #f093fb 0%, #f5576c 100%)",
            "linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)",
            "linear-gradient(135deg, #fa709a 0%, #fee140 100%)",
            "linear-gradient(135deg, #a8edea 0%, #fed6e3 100%)"
        ]
        
        cols = [col1, col2, col3, col4, col5, col6]
        for i, (metric_name, metric_value) in enumerate(metrics.items()):
            with cols[i]:
                st.markdown(
                    make_metric_card(f"{metric_value:.4f}", metric_name, card_colors[i]),
                    unsafe_allow_html=True
                )
        
        st.markdown("---")
        
        # confusion matrix + radar side by side
        left_col, right_col = st.columns(2)
        
        with left_col:
            st.markdown("### Confusion Matrix")
            fig_cm = plot_confusion_matrix(cm)
            st.plotly_chart(fig_cm, use_container_width=True)
        
        with right_col:
            st.markdown("### Metrics Radar")
            fig_radar = plot_metrics_radar(metrics)
            st.plotly_chart(fig_radar, use_container_width=True)
        
        st.markdown("---")
        
        # classification report table
        st.markdown("### Classification Report")
        report_df = pd.DataFrame(report).transpose()
        report_df = report_df.round(4)
        st.dataframe(
            report_df.style.background_gradient(cmap='RdYlGn', subset=['precision', 'recall', 'f1-score']), 
            use_container_width=True
        )
        
        # feature importance if available
        importance = pipeline.get_feature_importance(selected_model)
        if importance is not None:
            st.markdown("---")
            st.markdown("### Feature Importance")
            fig_imp = plot_feature_importance(importance)
            st.plotly_chart(fig_imp, use_container_width=True)
    
    # --- Tab 3: Model Comparison ---
    with tab3:
        st.markdown("## Model Comparison")
        
        with st.spinner("Evaluating all models..."):
            results_df = pipeline.evaluate_all_models()
        
        fig_comp = plot_model_comparison(results_df)
        st.plotly_chart(fig_comp, use_container_width=True)
        
        st.markdown("---")
        
        st.markdown("### Detailed Metrics")
        styled_df = results_df.style.background_gradient(
            cmap='RdYlGn',
            subset=['Accuracy', 'AUC Score', 'Precision', 'Recall', 'F1 Score', 'MCC Score']
        ).format({
            'Accuracy': '{:.4f}', 'AUC Score': '{:.4f}',
            'Precision': '{:.4f}', 'Recall': '{:.4f}',
            'F1 Score': '{:.4f}', 'MCC Score': '{:.4f}'
        })
        st.dataframe(styled_df, use_container_width=True)
        
        # highlight best model
        best_idx = results_df['F1 Score'].idxmax()
        best_name = results_df.loc[best_idx, 'Model']
        best_f1 = results_df.loc[best_idx, 'F1 Score']
        st.success(f"Best Model (by F1 Score): **{best_name}** with F1 = {best_f1:.4f}")
    
    # --- Tab 4: Predictions ---
    with tab4:
        st.markdown("## Make Predictions")
        
        if uploaded_file is not None:
            try:
                test_data = pd.read_csv(uploaded_file)
                st.success(f"Uploaded: {uploaded_file.name} ({len(test_data)} rows)")
                
                st.markdown("### Data Preview")
                st.dataframe(test_data.head(10), use_container_width=True)
                
                if st.button("Generate Predictions", type="primary"):
                    with st.spinner("Preprocessing and predicting..."):
                        has_labels = 'Churn' in test_data.columns
                        
                        if has_labels:
                            X_test = test_data.drop('Churn', axis=1)
                            y_true = test_data['Churn']
                        else:
                            X_test = test_data
                            y_true = None
                        
                        # preprocess the uploaded data using our fitted preprocessor
                        X_processed = pipeline.preprocessor.preprocess_new_data(X_test)
                        y_pred, y_proba = pipeline.predict(selected_model, X_processed)
                        
                        # show results
                        result_df = test_data.copy()
                        result_df['Prediction'] = y_pred
                        result_df['Churn_Probability'] = y_proba
                        
                        st.markdown("### Prediction Results")
                        st.dataframe(result_df, use_container_width=True)
                        
                        # if we have ground truth labels, show metrics
                        if has_labels:
                            st.markdown("### Evaluation on Uploaded Data")
                            from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
                            
                            acc = accuracy_score(y_true, y_pred)
                            f1 = f1_score(y_true, y_pred)
                            auc = roc_auc_score(y_true, y_proba)
                            
                            c1, c2, c3 = st.columns(3)
                            with c1:
                                st.metric("Accuracy", f"{acc:.4f}")
                            with c2:
                                st.metric("F1 Score", f"{f1:.4f}")
                            with c3:
                                st.metric("AUC Score", f"{auc:.4f}")
                        
                        # download button
                        csv = result_df.to_csv(index=False)
                        st.download_button(
                            label="Download Predictions",
                            data=csv,
                            file_name="predictions.csv",
                            mime="text/csv"
                        )
                        
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
        else:
            st.info("Please upload a CSV file from the sidebar to make predictions.")
            
            st.markdown("### Expected Data Format")
            st.markdown("Upload raw data and the preprocessing will be applied automatically.")
            
            # sample data to show the user what format to use
            sample = pd.DataFrame({
                'customerID': ['1234-ABCD', '5678-EFGH'],
                'gender': ['Male', 'Female'],
                'SeniorCitizen': [0, 1],
                'Partner': ['Yes', 'No'],
                'Dependents': ['No', 'No'],
                'tenure': [12, 24],
                'PhoneService': ['Yes', 'Yes'],
                'MultipleLines': ['No', 'Yes'],
                'InternetService': ['DSL', 'Fiber optic'],
                'OnlineSecurity': ['No', 'Yes'],
                'OnlineBackup': ['Yes', 'No'],
                'DeviceProtection': ['No', 'Yes'],
                'TechSupport': ['No', 'No'],
                'StreamingTV': ['No', 'Yes'],
                'StreamingMovies': ['No', 'Yes'],
                'Contract': ['Month-to-month', 'Two year'],
                'PaperlessBilling': ['Yes', 'No'],
                'PaymentMethod': ['Electronic check', 'Bank transfer (automatic)'],
                'MonthlyCharges': [29.85, 85.50],
                'TotalCharges': ['358.20', '2052.00']
            })
            st.dataframe(sample, use_container_width=True)
    
    # --- Tab 5: Data Explorer ---
    with tab5:
        st.markdown("## Data Explorer")
        
        df = pipeline.df_cleaned
        
        if df is not None:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Records", f"{len(df):,}")
            with col2:
                st.metric("Features", len(df.columns) - 1)
            with col3:
                churn_pct = (df['Churn'] == 'Yes').mean() * 100
                st.metric("Churn Rate", f"{churn_pct:.1f}%")
            
            st.markdown("---")
            
            st.markdown("### Dataset Preview (Cleaned)")
            st.dataframe(df.head(100), use_container_width=True)
            
            st.markdown("---")
            
            st.markdown("### Feature Distributions")
            
            col1, col2 = st.columns(2)
            
            with col1:
                churn_counts = df['Churn'].value_counts()
                fig_churn = px.pie(
                    values=churn_counts.values,
                    names=churn_counts.index,
                    title='Churn Distribution',
                    color_discrete_sequence=['#2ed573', '#ff6b6b'],
                    hole=0.4
                )
                fig_churn.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', 
                    plot_bgcolor='rgba(0,0,0,0)', 
                    font=dict(color='white')
                )
                st.plotly_chart(fig_churn, use_container_width=True)
            
            with col2:
                fig_charges = px.histogram(
                    df, x='MonthlyCharges', color='Churn',
                    title='Monthly Charges by Churn Status',
                    color_discrete_sequence=['#2ed573', '#ff6b6b'],
                    barmode='overlay'
                )
                fig_charges.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', 
                    plot_bgcolor='rgba(0,0,0,0)', 
                    font=dict(color='white')
                )
                st.plotly_chart(fig_charges, use_container_width=True)
    
    # footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #a8b2d1; padding: 20px;">
        <p>Telco Customer Churn Prediction | MTech ML Project</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
