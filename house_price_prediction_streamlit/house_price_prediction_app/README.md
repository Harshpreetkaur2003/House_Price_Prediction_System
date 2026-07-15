# House Price Prediction Streamlit App

A beginner-friendly machine learning project that predicts house prices using Multiple Linear Regression.

## Features

- Interactive Streamlit user interface
- Multiple numerical input features
- Categorical location feature
- Missing-value preprocessing
- Feature scaling
- One-hot encoding
- Multiple Linear Regression
- R², MAE and RMSE model evaluation
- Actual-versus-predicted chart
- Sample housing CSV dataset

## Project Structure

```text
house_price_prediction_app/
├── app.py
├── house_data.csv
├── requirements.txt
└── README.md
```

## Run the Project

Open a terminal inside the project folder.

### 1. Create a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start Streamlit

```bash
streamlit run app.py
```

The application will open in your browser.

## Regression Formula

Multiple Linear Regression estimates price using:

```text
Price = b0 + b1X1 + b2X2 + ... + bnXn
```

Here, the input variables include area, bedrooms, bathrooms, house age, floors, parking spaces, distance from the city centre and location.
