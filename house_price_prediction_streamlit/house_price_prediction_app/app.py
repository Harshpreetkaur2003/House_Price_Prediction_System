import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #eef7f3 0%, #f8fbff 100%);
    }

    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #163832;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #49645e;
        margin-bottom: 25px;
    }

    .prediction-box {
        padding: 24px;
        border-radius: 18px;
        background: white;
        border: 1px solid #d9ebe5;
        box-shadow: 0 8px 24px rgba(21, 56, 50, 0.08);
        text-align: center;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #dcece7;
        padding: 14px;
        border-radius: 14px;
    }

    .stButton > button {
        width: 100%;
        border-radius: 10px;
        font-weight: 700;
        padding: 0.7rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)


DATA_PATH = Path(__file__).parent / "house_data.csv"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_model(data):
    X = data.drop(columns=["Price"])
    y = data["Price"]

    numeric_features = [
        "Area_sqft",
        "Bedrooms",
        "Bathrooms",
        "House_Age",
        "Floors",
        "Parking_Spaces",
        "Distance_from_City_km"
    ]

    categorical_features = ["Location"]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", drop="first")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features)
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression())
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "R2": r2_score(y_test, predictions),
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions))
    }

    comparison = pd.DataFrame({
        "Actual Price": y_test.values,
        "Predicted Price": predictions
    }).reset_index(drop=True)

    return model, metrics, comparison


data = load_data()
model, metrics, comparison = train_model(data)

st.markdown('<div class="main-title">🏠 House Price Prediction</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Predict a house price using Multiple Linear Regression.</div>',
    unsafe_allow_html=True
)

tab1, tab2, tab3 = st.tabs(
    ["Price Prediction", "Model Performance", "Dataset"]
)

with tab1:
    st.subheader("Enter House Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        area = st.number_input(
            "Area (sq. ft.)",
            min_value=300,
            max_value=10000,
            value=1800,
            step=50
        )

        bedrooms = st.number_input(
            "Bedrooms",
            min_value=1,
            max_value=10,
            value=3,
            step=1
        )

        bathrooms = st.number_input(
            "Bathrooms",
            min_value=1,
            max_value=8,
            value=2,
            step=1
        )

    with col2:
        house_age = st.number_input(
            "House Age (years)",
            min_value=0,
            max_value=100,
            value=5,
            step=1
        )

        floors = st.number_input(
            "Floors",
            min_value=1,
            max_value=5,
            value=2,
            step=1
        )

        parking = st.number_input(
            "Parking Spaces",
            min_value=0,
            max_value=6,
            value=1,
            step=1
        )

    with col3:
        distance = st.number_input(
            "Distance from City Centre (km)",
            min_value=0.0,
            max_value=100.0,
            value=8.0,
            step=0.5
        )

        location = st.selectbox(
            "Location Type",
            options=sorted(data["Location"].unique())
        )

    predict_button = st.button(
        "Predict House Price",
        type="primary"
    )

    if predict_button:
        input_data = pd.DataFrame({
            "Area_sqft": [area],
            "Bedrooms": [bedrooms],
            "Bathrooms": [bathrooms],
            "House_Age": [house_age],
            "Floors": [floors],
            "Parking_Spaces": [parking],
            "Distance_from_City_km": [distance],
            "Location": [location]
        })

        predicted_price = max(float(model.predict(input_data)[0]), 0)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="prediction-box">
                <h3 style="color:#49645e;">Estimated House Price</h3>
                <h1 style="color:#163832;">₹ {predicted_price:,.0f}</h1>
                <p style="color:#6b807b;">
                    This is an ML estimate based on the supplied property details.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.info(
            "This prediction is for demonstration. Actual market prices also depend "
            "on neighbourhood, demand, amenities, construction quality and legal factors."
        )

with tab2:
    st.subheader("Regression Model Evaluation")

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric("R² Score", f"{metrics['R2']:.3f}")
    metric_col2.metric("Mean Absolute Error", f"₹ {metrics['MAE']:,.0f}")
    metric_col3.metric("Root Mean Squared Error", f"₹ {metrics['RMSE']:,.0f}")

    st.markdown("#### Actual Price vs Predicted Price")
    st.scatter_chart(
        comparison,
        x="Actual Price",
        y="Predicted Price",
        height=420
    )

    st.markdown("#### Sample Test Predictions")
    display_comparison = comparison.head(20).copy()
    display_comparison["Difference"] = (
        display_comparison["Actual Price"]
        - display_comparison["Predicted Price"]
    )
    st.dataframe(
        display_comparison.style.format({
            "Actual Price": "₹ {:,.0f}",
            "Predicted Price": "₹ {:,.0f}",
            "Difference": "₹ {:,.0f}"
        }),
        use_container_width=True
    )

with tab3:
    st.subheader("House Price Dataset")

    st.write(
        f"The model is trained on **{len(data)} records** with "
        f"**{data.shape[1] - 1} input features**."
    )

    st.dataframe(data.head(50), use_container_width=True)

    st.markdown("#### Summary Statistics")
    st.dataframe(data.describe(), use_container_width=True)
