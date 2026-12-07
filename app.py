
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Customer Purchase Prediction",
    page_icon="🛍️",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
}

.main-title {
    font-size: 36px;
    font-weight: 750;
    color: #243b53;
}

.subtitle {
    color: #627d98;
    font-size: 17px;
}

div[data-testid="stMetric"] {
    background-color: #262730;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #41424b;
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
    color: #cbd5e1 !important;
}

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] div {
    color: #ffffff !important;
}

.footer {
    text-align: center;
    color: #829ab1;
    padding: 25px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_customer_purchase_model.pkl"

model = joblib.load(MODEL_PATH)

# ---------------- SESSION HISTORY ----------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">🛍️ Customer Intelligence Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Based Customer Purchase Prediction</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- NAVIGATION ----------------

tab1, tab2 = st.tabs([
    "🔮 Predict Customer",
    "📋 Prediction History"
])

# ==================================================
# TAB 1: PREDICTION
# ==================================================

with tab1:

    input_col, result_col = st.columns([1, 1.3], gap="large")

    with input_col:

        st.subheader("👤 Customer Information")
        st.write("Enter customer details below.")

        with st.container(border=True):

            age = st.number_input(
                "Customer Age",
                min_value=18,
                max_value=60,
                value=30,
                step=1
            )

            salary = st.number_input(
                "Estimated Salary (₹)",
                min_value=15000,
                max_value=150000,
                value=50000,
                step=1000
            )

            predict_button = st.button(
                "🔍 Predict Purchase",
                type="primary",
                use_container_width=True
            )

    with result_col:

        st.subheader("📊 Prediction Analysis")

        if predict_button:

            input_data = pd.DataFrame({
                "Age": [age],
                "EstimatedSalary": [salary]
            })

            prediction = model.predict(input_data)[0]
            probabilities = model.predict_proba(input_data)[0]

            purchase_probability = probabilities[1] * 100
            non_purchase_probability = probabilities[0] * 100

            # Save prediction in session history

            record = {
                "Date & Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                "Age": age,
                "Estimated Salary (₹)": salary,
                "Prediction": (
                    "Purchased" if prediction == 1
                    else "Not Purchased"
                ),
                "Purchase Probability (%)": round(
                    purchase_probability, 2
                ),
                "Non-Purchase Probability (%)": round(
                    non_purchase_probability, 2
                )
            }

            st.session_state.prediction_history.append(record)

            with st.container(border=True):

                if prediction == 1:
                    st.success("✅ Customer is likely to purchase!")
                else:
                    st.warning("❌ Customer is unlikely to purchase.")

                st.markdown("### Prediction Probabilities")

                metric1, metric2 = st.columns(2)

                with metric1:
                    st.metric(
                        "Purchase",
                        f"{purchase_probability:.2f}%"
                    )

                with metric2:
                    st.metric(
                        "Non-Purchase",
                        f"{non_purchase_probability:.2f}%"
                    )

                # Probability visualization

                probability_df = pd.DataFrame({
                    "Outcome": ["Purchase", "Non-Purchase"],
                    "Probability (%)": [
                        purchase_probability,
                        non_purchase_probability
                    ]
                })

                st.markdown("### 📈 Probability Comparison")

                st.bar_chart(
                    probability_df.set_index("Outcome")
                )

                st.caption(
                    "These are model-estimated probabilities, "
                    "not guarantees of actual customer behaviour."
                )

        else:

            st.info(
                "Enter customer details and click Predict Purchase "
                "to see the prediction analysis."
            )

    # Model information

    st.divider()
    st.subheader("🤖 Model Information")

    c1, c2, c3 = st.columns(3)

    c1.metric("Algorithm", "Random Forest")
    c2.metric("Test Accuracy", "90%")
    c3.metric("Input Features", "2")

# ==================================================
# TAB 2: PREDICTION HISTORY
# ==================================================

with tab2:

    st.subheader("📋 Customer Prediction History")

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        # Summary metrics

        total_predictions = len(history_df)

        purchased_count = (
            history_df["Prediction"] == "Purchased"
        ).sum()

        not_purchased_count = (
            history_df["Prediction"] == "Not Purchased"
        ).sum()

        m1, m2, m3 = st.columns(3)

        m1.metric("Total Predictions", total_predictions)
        m2.metric("Likely to Purchase", int(purchased_count))
        m3.metric("Unlikely to Purchase", int(not_purchased_count))

        st.divider()

        st.markdown("### Customer Records")

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        # CSV download

        csv_data = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download History as CSV",
            data=csv_data,
            file_name="customer_prediction_history.csv",
            mime="text/csv"
        )

        # Clear history

        if st.button("🗑️ Clear Prediction History"):
            st.session_state.prediction_history = []
            st.rerun()

    else:

        st.info(
            "No prediction history available yet. "
            "Make your first customer prediction to see records here."
        )

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    '<div class="footer">Customer Purchase Prediction | '
    'Random Forest Machine Learning Project</div>',
    unsafe_allow_html=True
)