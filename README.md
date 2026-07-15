# 🏠 House Price Prediction Streamlit App

A beginner-friendly machine learning web application that predicts house prices using **Multiple Linear Regression**.  
The project is built with **Python, Pandas, Scikit-learn, and Streamlit**.

---

## 📌 Project Overview

This application predicts the estimated price of a house based on multiple property features such as:

- Area in square feet
- Number of bedrooms
- Number of bathrooms
- House age
- Number of floors
- Parking spaces
- Distance from the city centre
- Location type

The model is trained using a sample housing dataset and displayed through an interactive Streamlit interface.

---

## 🚀 Features

- Interactive and user-friendly Streamlit interface
- House price prediction in Indian Rupees
- Multiple Linear Regression model
- Numerical and categorical feature handling
- Missing-value preprocessing
- Feature scaling
- One-hot encoding for location
- Model performance evaluation
- R² Score
- Mean Absolute Error
- Root Mean Squared Error
- Actual vs Predicted price visualization
- Dataset preview and statistical summary

---

## 🧠 Machine Learning Algorithm

The project uses **Multiple Linear Regression**.

The general equation is:

```text
Y = b₀ + b₁X₁ + b₂X₂ + b₃X₃ + ... + bₙXₙ
```

Where:

- `Y` = Predicted house price
- `b₀` = Intercept
- `b₁, b₂, ... bₙ` = Model coefficients
- `X₁, X₂, ... Xₙ` = House features

The model learns how each feature contributes to the final house price.

---

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- HTML and CSS for Streamlit styling

---

## 📁 Project Structure

```text
house_price_prediction_app/
│
├── app.py
├── house_data.csv
├── requirements.txt
└── README.md
```

### File Description

| File | Description |
|---|---|
| `app.py` | Main Streamlit application |
| `house_data.csv` | Sample dataset used for training |
| `requirements.txt` | Required Python libraries |
| `README.md` | Project documentation |

---

## ⚙️ Installation and Setup

### 1. Download or Clone the Project

Download the project folder or clone the repository.

```bash
git clone <your-repository-url>
```

Move inside the project folder:

```bash
cd house_price_prediction_app
```

---

### 2. Create a Virtual Environment

For Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

For macOS or Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

---

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

---

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open automatically in your browser.

The default local address is usually:

```text
http://localhost:8501
```

---

## 📊 Dataset Columns

| Column | Description |
|---|---|
| `Area_sqft` | Total house area in square feet |
| `Bedrooms` | Number of bedrooms |
| `Bathrooms` | Number of bathrooms |
| `House_Age` | Age of the house in years |
| `Floors` | Number of floors |
| `Parking_Spaces` | Number of parking spaces |
| `Distance_from_City_km` | Distance from city centre in kilometres |
| `Location` | Urban, suburban, or rural |
| `Price` | Actual house price |

---

## 🔄 Project Workflow

```text
Load Dataset
      ↓
Separate Features and Target
      ↓
Handle Missing Values
      ↓
Scale Numerical Features
      ↓
Encode Categorical Features
      ↓
Split Data into Training and Testing Sets
      ↓
Train Multiple Linear Regression Model
      ↓
Evaluate Model Performance
      ↓
Take User Input
      ↓
Predict House Price
```

---

## 📈 Model Evaluation Metrics

The application evaluates the model using:

### R² Score

Measures how much variation in house prices is explained by the model.

- Closer to `1` means better performance
- Closer to `0` means weaker performance

### Mean Absolute Error

Shows the average absolute difference between actual and predicted prices.

### Root Mean Squared Error

Penalizes larger prediction errors more strongly than MAE.

---

## 🖥️ Application Sections

### 1. Price Prediction

Users enter property information and receive an estimated house price.

### 2. Model Performance

Displays:

- R² Score
- Mean Absolute Error
- Root Mean Squared Error
- Actual vs Predicted price chart
- Sample test predictions

### 3. Dataset

Displays:

- Housing dataset
- Number of records
- Input features
- Summary statistics

---

## 📝 Example Input

```text
Area: 1800 sq. ft.
Bedrooms: 3
Bathrooms: 2
House Age: 5 years
Floors: 2
Parking Spaces: 1
Distance from City Centre: 8 km
Location: Urban
```

The application processes these values and returns an estimated property price.

---

## ⚠️ Disclaimer

This project is created for educational and demonstration purposes.

The predicted price may not represent the actual market value of a property. Real house prices can also depend on:

- Exact neighbourhood
- Construction quality
- Market demand
- Nearby amenities
- Legal status
- Property condition
- Economic conditions

---

## 🔮 Future Improvements

- Use a real-world housing dataset
- Add Ridge and Lasso Regression
- Compare multiple machine learning models
- Add feature importance analysis
- Add user dataset upload
- Save trained model using Joblib
- Add city and neighbourhood selection
- Deploy the application on Streamlit Community Cloud

---

## 👩‍💻 Author

**Harshpreet Kaur**

Machine Learning and Data Analytics Project

---

## ⭐ Support

If you found this project useful, consider giving the repository a star.
