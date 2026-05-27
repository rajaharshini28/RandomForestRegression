import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


st.set_page_config(
    page_title="Medical Insurance Cost Prediction",
    layout="wide"
)

st.title(" Medical Insurance Cost Prediction")
st.write("Predict insurance charges using Random Forest Regression")


df = pd.read_csv("insurance.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())



categorical_cols = df.select_dtypes(include=['object']).columns

for col in categorical_cols:
    df[col] = df[col].astype('category').cat.codes

# Features and target
X = df.drop("charges", axis=1)
y = df["charges"]



st.sidebar.header("Model Hyperparameters")

n_estimators = st.sidebar.slider(
    "Number of Trees",
    10,
    500,
    100,
    10
)

max_depth = st.sidebar.slider(
    "Max Depth",
    1,
    50,
    10
)

min_samples_split = st.sidebar.slider(
    "Min Samples Split",
    2,
    20,
    2
)

min_samples_leaf = st.sidebar.slider(
    "Min Samples Leaf",
    1,
    20,
    1
)

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.5,
    0.2
)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=42
)


model = RandomForestRegressor(
    n_estimators=n_estimators,
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf,
    random_state=42
)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)


mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

st.subheader("Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("MAE", f"{mae:,.2f}")
    st.metric("RMSE", f"{rmse:,.2f}")

with col2:
    st.metric("MSE", f"{mse:,.2f}")
    st.metric("R² Score", f"{r2:.4f}")



importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

st.subheader("Feature Importance")
st.bar_chart(
    importance_df.set_index("Feature")
)


st.subheader("Predict Insurance Cost")

age = st.slider("Age", 18, 100, 25)
sex = st.selectbox("Sex", ["male", "female"])
bmi = st.slider("BMI", 10.0, 50.0, 25.0)
children = st.slider("Children", 0, 10, 0)
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox(
    "Region",
    ["southwest", "southeast", "northwest", "northeast"]
)

# Encoding manually
sex = 1 if sex == "male" else 0
smoker = 1 if smoker == "yes" else 0

region_mapping = {
    "southwest": 3,
    "southeast": 2,
    "northwest": 1,
    "northeast": 0
}

region = region_mapping[region]

# Create input dataframe
input_data = pd.DataFrame({
    "age": [age],
    "sex": [sex],
    "bmi": [bmi],
    "children": [children],
    "smoker": [smoker],
    "region": [region]
})

# Prediction
prediction = model.predict(input_data)

st.success(
    f"Estimated Insurance Cost: ₹ {prediction[0]:,.2f}"
)


comparison_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

st.subheader("Actual vs Predicted")
st.dataframe(comparison_df.head(20))