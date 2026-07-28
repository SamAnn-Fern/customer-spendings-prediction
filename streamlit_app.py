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
">
Customer Spending Predictor
</h1>

<p style="
    color: dimgrey;
    font-size: 20px;
    margin-top: 5px;
">
Predict how much customers spend based on their information.
</p>
""", unsafe_allow_html=True)

st.markdown("""
<style>

/* Active track (filled part) */
.stSlider div[data-baseweb="slider"] > div > div:first-child {
    background-color: limegreen;
}

/* Inactive track (unfilled part) */
.stSlider div[data-baseweb="slider"] > div > div:nth-child(2) {
    background-color: white;
}

/* Slider thumb (circle) */
.stSlider div[data-baseweb="slider"] [role="slider"] {
    background-color: royalblue;
    border: 2px solid royalblue;
}

/* Number above the slider */
.stSlider div[data-testid="stThumbValue"] {
    color: royalblue;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)



# Define the input options
genders = ['Male', 'Female']
cities = ['New York', 'Los Angeles', 'Chicago', 'San Francisco', 'Miami', 'Houston']
membership_types = ['Gold', 'Silver', 'Bronze']
satisfaction_levels = ['Unsatisfied', 'Neutral', 'Satisfied']


# User inputs
st.markdown("""
<h2 style="
    color: darkblue;
    font-size: 40px;
    font-weight: bold;
">
Prediction Configuration
</h2>

<p style="
    color: dimgray;
    font-size: 16px;
    margin-bottom: 25px;
">
Enter the customer's information to predict their spending.
</p>
""", unsafe_allow_html=True)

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

/* Slider active track */
.stSlider div[data-baseweb="slider"] > div > div:first-child {
    background-color: limegreen;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    """
    <style>
    /* Active track (filled part) */
    .stSlider div[data-baseweb="slider"] > div > div:first-child {
        background-color: limegreen !important;
    }

    /* Inactive track (unfilled part) */
    .stSlider div[data-baseweb="slider"] > div > div:nth-child(2) {
        background-color: limegreen !important;
    }

    /* Slider thumb (the circle) */
    .stSlider div[data-baseweb="slider"] > div > div > div {
        background-color: limegreen !important;
        border: 2px solid green !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)



with st.container(border=True):

    col1, col2 = st.columns(2, gap="large")

    # ---------------------------
    # Left Column - Text Boxes
    # ---------------------------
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

        satisfaction_selected = st.selectbox(
            "Satisfaction Level",
            satisfaction_levels
        )

        discount_applied = st.checkbox(
            "Discount Applied?"
        )

    # ---------------------------
    # Right Column - Sliders
    # ---------------------------
    with col2:

        age_selected = st.slider(
            "Select Age",
            min_value=18,
            max_value=80,
            value=30
        )

        items_purchased = st.slider(
            "Number of Items Purchased",
            min_value=0,
            max_value=50,
            value=5
        )

        average_rating = st.slider(
            "Average Rating",
            min_value=1.0,
            max_value=5.0,
            value=4.0,
            step=0.1
        )

        days_since_last_purchase = st.slider(
            "Days Since Last Purchase",
            min_value=0,
            max_value=365,
            value=30
        )

    st.divider()

    left, middle, right = st.columns([1, 2, 1])

    with middle:
        predict = st.button(
            "Predict Customer Spend",
            use_container_width=True
        )

    st.divider()


    # Create a DataFrame from user inputs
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

    # Map Satisfaction Level to numeric
    mapping = {"Unsatisfied": 0, "Neutral": 1, "Satisfied": 2}
    df_input["Satisfaction Numeric"] = df_input["Satisfaction Level"].map(mapping)

    # One-hot encode categorical features
    df_input = pd.get_dummies(df_input, 
                              columns=["Gender", "City", "Membership Type"], 
                              drop_first=True)

    # Apply log transforms
    df_input["ItemsPurchased_log"] = np.log1p(df_input["Items Purchased"])
    df_input["DaysSinceLastPurchase_log"] = np.log1p(df_input["Days Since Last Purchase"])

    # Align with training features
    df_input = df_input.reindex(columns=model.feature_names_in_, fill_value=0)

    # Predict
    y_pred = model.predict(df_input)[0]
    st.success(f"Predicted Total Spend: ${y_pred:,.2f}")
