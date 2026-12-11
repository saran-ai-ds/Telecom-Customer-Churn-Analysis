import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load('churn_model.pkl')

# Load feature names
feature_names = joblib.load('feature_names.pkl')

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.sidebar.title("📊 Project Information")

st.sidebar.write("**Project:** Telecom Customer Churn Analysis")

st.sidebar.write("""
**Objective:**  
Predict customers who are likely to leave a telecom service.
""")

st.sidebar.write("**Machine Learning Model:** Random Forest")

st.sidebar.write("**Dataset:** Iranian Telecom Customer Churn")

st.sidebar.divider()

st.sidebar.caption("Developed using Python and Streamlit.")

st.title("📊 Telecom Customer Churn Analysis")

st.markdown("""
### Understand customers. Predict churn. Improve retention.

An interactive machine learning dashboard that analyzes
telecom customer behavior and predicts the likelihood of churn.
""")

st.caption("Built using Python, Pandas, Scikit-learn and Streamlit.")

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Overview",
    "📊 Analytics",
    "🔍 Prediction",
    "📋 Dataset"
])
st.divider()
# Model Performance
with tab1:
    st.header("📈 Model Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Model Accuracy", "95.09%")
    with col2:
        st.metric("Churn Precision", "84%")
    with col3:
        st.metric("Churn Recall", "85%")
    st.divider()

    # Customer Churn Analytics Section
    st.header("📊 Customer Churn Analytics")

    # Load and clean dataset
    churn_data = pd.read_csv("Customer Churn.csv")

    # Remove duplicate records
    churn_data = churn_data.drop_duplicates()

    # Calculate customer statistics
    total_customers = len(churn_data)
    churned_customers = (churn_data['Churn'] == 1).sum()
    stayed_customers = (churn_data['Churn'] == 0).sum()


    # Display metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Customers", total_customers)

    with col2:
        st.metric("Customers Stayed", stayed_customers)

    with col3:
        st.metric("Customers Churned", churned_customers)

    churn_rate = (churned_customers / total_customers) * 100
    
    with col4:
        st.metric("Overall Churn Rate", f"{churn_rate:.2f}%")

    st.divider()
    # Churn distribution
    st.subheader("Customer Churn Distribution")

    churn_counts = churn_data['Churn'].value_counts().sort_index()

    churn_counts.index = ['Stayed', 'Churned']

    st.bar_chart(churn_counts)

with tab2:
    st.header("📊 Important Churn Factors")

    # Create feature importance DataFrame
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by='Importance',
        ascending=True
    )

    # Display chart
    st.subheader("Importance of Features in Predicting Churn")
    st.bar_chart(
        importance_df.set_index('Feature')
    )

    st.divider()

    st.subheader("Churn Rate by Customer Complaints")

    complaint_churn = pd.crosstab(
        churn_data['Complains'],
        churn_data['Churn'],
        normalize='index'
    ) * 100

    complaint_churn.columns = ['Stayed', 'Churned']
    complaint_churn.index = ['No Complaints', 'Has Complaints']

    st.bar_chart(complaint_churn)

with tab3:
    st.header("🔍 Customer Churn Prediction")
    st.write("Enter the customer's details below.")

    # Create input fields
    user_input = {}

    col1, col2 = st.columns(2)

    with col1:
        user_input['Call  Failure'] = st.number_input(
            "Call Failure", min_value=0, value=5
        )

        user_input['Complains'] = st.selectbox(
            "Complains", [0, 1]
        )

        user_input['Subscription  Length'] = st.number_input(
            "Subscription Length", min_value=0, value=30
        )

        user_input['Charge  Amount'] = st.number_input(
            "Charge Amount", min_value=0, value=1
        )

        user_input['Seconds of Use'] = st.number_input(
            "Seconds of Use", min_value=0, value=3000
        )

        user_input['Frequency of use'] = st.number_input(
            "Frequency of Use", min_value=0, value=50
        )

        
    with col2:
        user_input['Frequency of SMS'] = st.number_input(
            "Frequency of SMS", min_value=0, value=20
        )

        user_input['Distinct Called Numbers'] = st.number_input(
            "Distinct Called Numbers", min_value=0, value=20
        )

        user_input['Age Group'] = st.number_input(
            "Age Group", min_value=1, max_value=5, value=3
        )

        user_input['Tariff Plan'] = st.selectbox(
            "Tariff Plan", [1, 2]
        )

        user_input['Age'] = st.number_input(
            "Age", min_value=18, max_value=100, value=30
        )

        user_input['Customer Value'] = st.number_input(
            "Customer Value", min_value=0.0, value=200.0
        )

    # Prediction button
    if st.button("Predict Churn"):

        input_df = pd.DataFrame([user_input])
        input_df = input_df[feature_names]

        # Make prediction
        prediction = model.predict(input_df)

        # Get churn probability
        probability = model.predict_proba(input_df)[0][1]

        st.subheader("Prediction Result")

        if prediction[0] == 1:
            st.error("⚠️ This customer is likely to churn.")
        else:
            st.success("✅ This customer is likely to stay.")

        # Display probability
        st.write("### Churn Probability")

        st.progress(float(probability))

        st.write(f"Estimated churn probability: {probability:.2%}")

with tab4:
    st.header("📋 Dataset Preview")

    st.write("Explore the customer dataset used for this analysis.")

    st.dataframe(churn_data.head(10), use_container_width=True)

    st.subheader("📥 Download Dataset")

    csv = churn_data.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="Download Customer Dataset",
        data=csv,
        file_name="customer_churn_data.csv",
        mime="text/csv"
    )

    st.divider()

st.caption("""
**Disclaimer:** Predictions are generated using a machine learning
model trained on historical telecom customer data. Results are
estimates and should not be treated as guaranteed outcomes.
""")