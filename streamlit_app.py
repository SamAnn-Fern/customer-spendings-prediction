import joblib
import streamlit as st
import numpy as np
import pandas as pd

# Load trained model
model = joblib.load("random_forest_model.pkl")

st.markdown("""
<style>

.stApp{
    background-color: honeydew;
}

</style>
""", unsafe_allow_html=True)

# Streamlit app
st.markdown("""
<h1 style="
    color: royalblue;
    font-size: 50px;
    font-weight: bold;
    margin-bottom: 5px;
">
Customer Spending Predictor
</h1>

<p style="
    color: dimgrey;
    font-size: 20px;
    margin-top: 0px;
">
Predict how much customers spend based on their information.
</p>
""", unsafe_allow_html=True)

with st.sidebar:

    st.markdown("""
    <div style="
        background-color: royalblue;
        color: white;
        padding: 18px;
        border-radius: 12px;
    ">

    <h3 style="color:white;">About this Predictor</h3>

    <b>Model</b><br>
    Random Forest<br><br>

    <b>Dataset</b><br>
    Customer Shopping Trends Dataset<br><br>

    <b>Prediction</b><br>
    Estimated Customer Spending<br><br>

    <b>Input Features</b><br>
    • Gender<br>
    • Age<br>
    • City<br>
    • Membership Type<br>
    • Satisfaction Level<br>
    • Items Purchased<br>
    • Average Rating<br>
    • Days Since Last Purchase<br>
    • Discount Applied

    </div>
    """, unsafe_allow_html=True)



# Define the input options
genders = ['Male', 'Female']
cities = ['New York', 'Los Angeles', 'Chicago', 'San Francisco', 'Miami', 'Houston']
membership_types = ['Gold', 'Silver', 'Bronze']
satisfaction_levels = ['Unsatisfied', 'Neutral', 'Satisfied']


st.markdown("""
<style>

/* All widget labels */
label {
    color: royalblue;
    font-weight: 600;
}

/* Text inside labels */
label p {
    color: royalblue;
    font-weight: 600;
}

/* Container heading */
h5 {
    color: darkblue;
}

</style>
""", unsafe_allow_html=True)



with st.container(border=True):

    st.markdown("""
    <h2 style="
        color: rgb(30,30,80);
        font-size:38px;
        font-weight:bold;">
        PREDICTION CONFIGURATION
    </h2>
    """, unsafe_allow_html=True)

    st.divider()

    # Three columns INSIDE the container
    col1, col2, col3 = st.columns(3, gap="large")

    # ============================
    # COLUMN 1
    # ============================
    with col1:

        gender_selected = st.selectbox(
            "Select Gender",
            genders
        )

        city_selected = st.selectbox(
            "Select City",
            cities
        )

        membership_selected = st.selectbox(
            "Select Membership Type",
            membership_types
        )

    # ============================
    # COLUMN 2
    # ============================
    with col2:

        age_selected = st.number_input(
            "Select Age",
            min_value=18,
            max_value=80,
            value=30,
            step=1
        )

        items_purchased = st.number_input(
            "Number of Items Purchased",
            min_value=0,
            max_value=50,
            value=5,
            step=1
        )

        satisfaction_selected = st.selectbox(
            "Satisfaction Level",
            satisfaction_levels
        )

    # ============================
    # COLUMN 3
    # ============================
    with col3:

        days_since_last_purchase = st.number_input(
            "Days Since Last Purchase",
            min_value=0,
            max_value=365,
            value=30,
            step=1
        )

        average_rating = st.number_input(
            "Average Rating",
            min_value=1.0,
            max_value=5.0,
            value=4.0,
            step=0.1,
            format="%.1f"
        )

        st.write("")
        st.write("")

        discount_applied = st.checkbox(
            "Discount Applied?"
        )

    st.divider()

    left, middle, right = st.columns([1.2, 1, 1.2])


    predict = st.button(
    "Predict Customer Spend",
    use_container_width=True
)

    st.markdown("""
<style>

/* Button */
.stButton > button {
    background-color: white;
    color: royalblue;
    border: 2px solid royalblue;
    border-radius: 10px;
    font-size: 20px;
    font-weight: bold;
    height: 55px;
    transition: all 0.3s ease;
}

/* Hover effect */
.stButton > button:hover {
    background-color: royalblue;
    color: white;
    border: 2px solid royalblue;
}

/* When clicked */
.stButton > button:active {
    background-color: royalblue;
    color: white;
}

/* Keep keyboard focus blue as well */
.stButton > button:focus {
    background-color: royalblue;
    color: white;
    border: 2px solid royalblue;
    box-shadow: none;
}

</style>
""", unsafe_allow_html=True)

if predict:

    # ============================
    # Create DataFrame
    # ============================
    df_input = pd.DataFrame({
        "Gender": [gender_selected],
        "Age": [age_selected],
        "City": [city_selected],
        "Membership Type": [membership_selected],
        "Items Purchased": [items_purchased],
        "Average Rating": [average_rating],
        "Discount Applied": [discount_applied],
        "Days Since Last Purchase": [days_since_last_purchase],
        "Satisfaction Level": [satisfaction_selected]
    })

    # ============================
    # Convert Satisfaction Level
    # ============================
    mapping = {
        "Unsatisfied": 0,
        "Neutral": 1,
        "Satisfied": 2
    }

    df_input["Satisfaction Numeric"] = (
        df_input["Satisfaction Level"].map(mapping)
    )

    # ============================
    # One-hot encode categorical variables
    # ============================
    df_input = pd.get_dummies(
        df_input,
        columns=["Gender", "City", "Membership Type"],
        drop_first=True
    )

    # ============================
    # Feature Engineering
    # ============================
    df_input["ItemsPurchased_log"] = np.log1p(
        df_input["Items Purchased"]
    )

    df_input["DaysSinceLastPurchase_log"] = np.log1p(
        df_input["Days Since Last Purchase"]
    )

    # ============================
    # Match model features
    # ============================
    df_input = df_input.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    # ============================
    # Predict
    # ============================
    y_pred = model.predict(df_input)[0]

    # ============================
    # Display Prediction
    # ============================
    st.success(f" Predicted Total Spend: ${y_pred:,.2f}")

    st.metric(
        label="Predicted Customer Spending",
        value=f"${y_pred:,.2f}"
    )

    st.markdown("### Spending Analysis")
    st.caption("Interpretation of the predicted customer spending.")

    # ============================
    # Spending Interpretation
    # ============================
    if y_pred >= 700:

        st.success("""
        **High Spending Customer**

        This customer is predicted to have **high spending potential**.

        Recommended actions:
        - Offer premium products.
        - Recommend more memberships.
        - Provide more rewards.
        """)

    elif y_pred >= 500:

        st.info("""
        **Moderate Spending Customer**

        This customer is predicted to have **moderate spending potential**.

        Recommended actions:
        - Recommend popular products.
        - Send personalized promotions.
        - Encourage repeated purchases.
        """)

    else:

        st.warning("""
        **Low Spending Customer**

        This customer is predicted to have **lower spending potential**.

        Recommended actions:
        - Offer discounts.
        - Provide more vouchers.
        - Promote seasonal sales.
        """)