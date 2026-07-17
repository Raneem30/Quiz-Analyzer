import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import your EXACT project model architectures
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix, classification_report

# --- STEP 1: PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Quiz Analyzer Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- STEP 2: LOAD DATA AND RE-FIT YOUR PROJECT MODELS ---
@st.cache_resource
def prepare_ml_pipeline():
    # Load dataset clean base
    df = pd.read_csv("tseting_machine.csv")
    df = df.drop_duplicates()
    
    # Filter target dimensions
    feature_cols = ['topic', 'study_hours', 'GPA', 'correct_answer']
    X = df[feature_cols]
    y = df['difficulty'].values
    
    # Fit target string labels to values
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Setup transformer structure matching notebook matrix configurations
    ct = ColumnTransformer(
        transformers=[
            ('encoder', OneHotEncoder(handle_unknown='ignore'), ['topic']),
            ('scaler', StandardScaler(), ['study_hours', 'GPA'])
        ],
        remainder='passthrough'
    )
    
    # Crucial Fix: Forced to dense array format using .toarray() so GaussianNB runs smoothly
    X_transformed = ct.fit_transform(X).toarray()
    
    # Train your exact notebook model list
    models = {}
    
    # 1. Logistic Regression
    models["Logistic Regression"] = LogisticRegression(max_iter=1000, solver='lbfgs', multi_class='multinomial')
    models["Logistic Regression"].fit(X_transformed, y_encoded)
    
    # 2. Decision Tree Classifier
    models["Decision Tree Classifier"] = DecisionTreeClassifier(max_depth=6, random_state=42)
    models["Decision Tree Classifier"].fit(X_transformed, y_encoded)
    
    # 3. Naive Bayes
    models["Naive Bayes"] = GaussianNB()
    models["Naive Bayes"].fit(X_transformed, y_encoded)
    
    # 4. Support Vector Machine (SVM)
    models["Support Vector Machine (SVM)"] = SVC(probability=True, random_state=42)
    models["Support Vector Machine (SVM)"].fit(X_transformed, y_encoded)
    
    # 5. Artificial Neural Network (ANN)
    models["Artificial Neural Network (ANN)"] = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    models["Artificial Neural Network (ANN)"].fit(X_transformed, y_encoded)
    
    return df, ct, le, models, X_transformed, y_encoded

# Execute cached processing extraction
df, ct, le, trained_models, X_transformed, y_encoded = prepare_ml_pipeline()

# --- STEP 3: APP SIDEBAR DESIGN WITH MODEL SELECTOR ---
st.sidebar.title("🎮 Control Workspace")
app_mode = st.sidebar.radio("📌 Navigation Options", ["Predict Question Difficulty", "Model Evaluation Analytics"])

st.sidebar.markdown("---")
st.sidebar.subheader("🤖 Brain Core Settings")

# Dropdown list matching your exact models
selected_model_name = st.sidebar.selectbox(
    "Choose Active Classifier Engine:",
    list(trained_models.keys())
)

active_model = trained_models[selected_model_name]

# --- STEP 4: PREDICTION INTERACTION INTERFACE ---
if app_mode == "Predict Question Difficulty":
    st.title("🎯 Live Evaluation Matrix Engine")
    st.markdown(f"Currently Active Model: **{selected_model_name}**")
    
    # Build your layout selectors for features
    topic_choice = st.selectbox("Select Core Subject Topic Track:", sorted(df['topic'].unique()))
    gpa_input = st.slider("Target Student Cumulative GPA Score:", 1.0, 4.0, 3.0, step=0.1)
    hours_input = st.slider("Preparation Study Target Allocation (Hours):", 0.0, 20.0, 5.0, step=0.5)
    status_input = st.radio("Target Answer Status Output Indicator:", [("Correct (1)", 1), ("Incorrect (0)", 0)], format_func=lambda x: x[0])[1]
    
    if st.button("Run Evaluation Profile Match", type="primary"):
        test_df = pd.DataFrame([{
            'topic': topic_choice,
            'study_hours': hours_input,
            'GPA': gpa_input,
            'correct_answer': status_input
        }])
        
        # Crucial Fix: Also forced single prediction inputs to dense format
        transformed_test = ct.transform(test_df).toarray()
        
        pred_num = active_model.predict(transformed_test)[0]
        pred_label = le.inverse_transform([pred_num])[0]
        
        if pred_label == 'easy':
            st.success(f"🎉 Predicted Class Match Result: {pred_label.upper()}")
        elif pred_label == 'medium':
            st.warning(f"⚠️ Predicted Class Match Result: {pred_label.upper()}")
        else:
            st.error(f"🚨 Predicted Class Match Result: {pred_label.upper()}")
            
        if hasattr(active_model, "predict_proba"):
            probs = active_model.predict_proba(transformed_test)[0]
            prob_df = pd.DataFrame({
                "Difficulty Tier": le.classes_,
                "Confidence Matrix Prob": [f"{p*100:.2f}%" for p in probs]
            })
            st.write("### Confidence Array Mapping:")
            st.table(prob_df)

# --- STEP 5: MODEL EVALUATION ANALYTICS (SPLIT MATCHING VERSION) ---
elif app_mode == "Model Evaluation Analytics":
    st.title("📈 Performance Evaluation Diagnostics")
    st.markdown(f"Displaying validation metrics dynamically for: **{selected_model_name}**")
    
    # Import the split tool
    from sklearn.model_selection import train_test_split
    
    # Mirror your notebook's exact splitting protocol (Assuming 80/20 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X_transformed, y_encoded, test_size=0.20, random_state=42
    )
    
    # Predict ONLY on the validation test partition, just like your notebook!
    y_pred = active_model.predict(X_test)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Dataset Class Distribution Balance")
        fig1, ax1 = plt.subplots(figsize=(6, 4.5))
        order_list = [o for o in ['easy', 'medium', 'hard'] if o in df['difficulty'].unique()]
        sns.countplot(x='difficulty', data=df, palette='Blues_d', order=order_list, ax=ax1)
        ax1.set_title("Ground Truth Counts in CSV")
        st.pyplot(fig1)
        
    with col2:
        st.subheader("🧩 Confusion Matrix Heatmap (Test Set Only)")
        # Calculate matrix using y_test instead of y_encoded
        cm = confusion_matrix(y_test, y_pred)
        
        fig2, ax2 = plt.subplots(figsize=(6, 4.5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=le.classes_, yticklabels=le.classes_, ax=ax2)
        ax2.set_xlabel('Predicted Difficulty Tiers')
        ax2.set_ylabel('Actual Ground Truth Tiers')
        ax2.set_title(f"Test Set Evaluation for {selected_model_name}")
        st.pyplot(fig2)
        
    st.markdown("---")
    st.subheader("📋 Mathematical Classification Report Matrix (Test Set Only)")
    
    # Generate report matching the test set partition
    report_dict = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose().iloc[:-3, :-1]
    
    st.dataframe(report_df.style.format("{:.2%}"), use_container_width=True)