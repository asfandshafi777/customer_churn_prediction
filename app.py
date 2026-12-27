import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(
    page_title="Churn Analytics",
    page_icon="📊",
    layout="wide"
)

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "evaluation" / "evaluation_results"

# Load CSS
css = BASE / "style.css"

if css.exists():
    st.markdown(
        f"<style>{css.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )


# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(
        RESULTS / "churn_pipeline.joblib"
    )


@st.cache_data
def load_metrics():
    with open(RESULTS / "metrics.json") as file:
        return json.load(file)


model = load_model()
metrics = load_metrics()

# Header
st.markdown("""
<div class="hero">
    <div class="eyebrow">CUSTOMER RETENTION SYSTEM</div>
    <h1>Churn Analytics</h1>
    <p>Predict customer churn and identify
    customers at risk of leaving.</p>
</div>
""", unsafe_allow_html=True)

# Performance metrics
a, b, c, d = st.columns(4)

a.metric(
    "Accuracy",
    f"{metrics['classification_report']['accuracy']:.2%}"
)

b.metric("ROC-AUC", f"{metrics['roc_auc']:.2%}")
c.metric("Recall", f"{metrics['recall']:.2%}")
d.metric("F1 Score", f"{metrics['f1']:.2%}")

predict_tab, performance_tab, about_tab = st.tabs([
    "Customer Prediction",
    "Model Performance",
    "About Project"
])

with predict_tab:

    st.subheader("Customer Information")

    with st.form("customer_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            st.markdown("### Personal Details")

            gender = st.selectbox(
                "Gender", ["Male", "Female"]
            )

            senior = st.selectbox(
                "Senior Citizen", ["No", "Yes"]
            )

            partner = st.selectbox(
                "Partner", ["No", "Yes"]
            )

            dependents = st.selectbox(
                "Dependents", ["No", "Yes"]
            )

            tenure = st.slider(
                "Tenure (Months)", 0, 72, 12
            )

            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

            multiple = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

        with col2:

            st.markdown("### Internet Services")

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            options = [
                "No", "Yes", "No internet service"
            ]

            security = st.selectbox(
                "Online Security", options
            )

            backup = st.selectbox(
                "Online Backup", options
            )

            protection = st.selectbox(
                "Device Protection", options
            )

            support = st.selectbox(
                "Tech Support", options
            )

            tv = st.selectbox(
                "Streaming TV", options
            )

            movies = st.selectbox(
                "Streaming Movies", options
            )

        with col3:

            st.markdown("### Billing Details")

            contract = st.selectbox(
                "Contract",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
            )

            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                value=70.0
            )

            total = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        # Ensure consistent service categories
        if phone == "No":
            multiple = "No phone service"
        elif multiple == "No phone service":
            multiple = "No"

        if internet == "No":
            security = backup = protection = support = tv = movies = (
                "No internet service"
            )
        else:
            security, backup, protection, support, tv, movies = [
                "No" if x == "No internet service" else x
                for x in [
                    security, backup, protection,
                    support, tv, movies
                ]
            ]

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": int(senior == "Yes"),
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        customer = customer[
            list(model.feature_names_in_)
        ]

        prediction = model.predict(customer)[0]

        class_index = list(model.classes_).index(1)

        probability = (
            model.predict_proba(customer)[0][class_index]
            * 100
        )

        st.subheader("Prediction Results")

        left, right = st.columns(2)

        with left:

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability,
                number={"suffix": "%"},
                title={"text": "Churn Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {
                        "color": "#38bdf8"
                    },
                    "steps": [
                        {
                            "range": [0, 30],
                            "color": "#14532d"
                        },
                        {
                            "range": [30, 50],
                            "color": "#854d0e"
                        },
                        {
                            "range": [50, 100],
                            "color": "#7f1d1d"
                        }
                    ]
                }
            ))

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font={"color": "#f1f5f9"},
                height=320,
                margin=dict(l=30, r=30, t=60, b=20)
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

        with right:

            if prediction == 1:
                st.error("Customer is likely to churn.")
                st.markdown("""
                ### Suggested retention actions
                - Offer a suitable discount.
                - Recommend a longer-term contract.
                - Improve customer support.
                - Review subscription charges.
                """)
            else:
                st.success("Customer is likely to stay.")
                st.markdown("""
                ### Suggested retention actions
                - Maintain service quality.
                - Offer loyalty rewards.
                - Monitor customer satisfaction.
                """)

            st.metric(
                "Estimated Churn Probability",
                f"{probability:.2f}%"
            )

            st.caption(
                "Model estimates are not guarantees "
                "of future customer behaviour."
            )


with performance_tab:

    st.subheader("Final Model Evaluation")

    c1, c2 = st.columns(2)

    with c1:

        names = [
            "Accuracy", "Precision",
            "Recall", "F1 Score", "ROC-AUC"
        ]

        values = [
            metrics["classification_report"]["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
            metrics["roc_auc"]
        ]

        chart = go.Figure(go.Bar(
            x=names,
            y=[v * 100 for v in values],
            marker_color="#38bdf8",
            text=[f"{v:.2%}" for v in values],
            textposition="outside"
        ))

        chart.update_layout(
            title="Model Performance Metrics",
            yaxis_range=[0, 110],
            yaxis_title="Percentage",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#f1f5f9"}
        )

        st.plotly_chart(
            chart, use_container_width=True
        )

    with c2:

        st.image(
            str(RESULTS / "confusion_matrix.png"),
            caption="Test Set Confusion Matrix",
            use_container_width=True
        )

    st.subheader("Classification Report")

    report = pd.DataFrame(
        metrics["classification_report"]
    ).transpose()

    st.dataframe(
        report.round(4),
        use_container_width=True
    )


with about_tab:

    st.header("About This Project")

    st.write("""
    This project predicts customer churn using
    machine learning and customer subscription data.

    The system compares Logistic Regression and
    Random Forest using hyperparameter tuning
    and stratified cross-validation.
    """)

    st.subheader("Project Statistics")

    a, b, c = st.columns(3)

    a.metric("Training Samples", "5,634")
    b.metric("Testing Samples", "1,409")
    c.metric("Input Features", "19")

    st.subheader("Technologies Used")

    st.write("""
    Python, Pandas, NumPy, Scikit-learn,
    Joblib, Streamlit, Plotly and GitHub.
    """)

st.markdown("""
<div class="footer">
    Customer Churn Prediction |
    Machine Learning Group Project
</div>
""", unsafe_allow_html=True)