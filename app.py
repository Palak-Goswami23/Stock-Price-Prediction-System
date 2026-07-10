import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Title
st.title("📈 Stock Price Prediction System using Machine Learning")

# Read Dataset
data = pd.read_csv("StockPrice.csv")

st.subheader("Dataset")
st.dataframe(data)

# Input & Output
X = data[['Open', 'High', 'Low', 'Volume']]
y = data['Close']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train
model = LinearRegression()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred)

# User Input
st.subheader("Enter Stock Details")

open_price = st.number_input("Open Price")
high_price = st.number_input("High Price")
low_price = st.number_input("Low Price")
volume = st.number_input("Volume")

if st.button("Predict Closing Price"):

    prediction = model.predict([[open_price, high_price, low_price, volume]])

    st.success(f"Predicted Closing Price : {prediction[0]:.2f}")

st.subheader("Model Accuracy")

st.write(f"R² Score : {accuracy:.2f}")

# Graph
st.subheader("Open Price vs Close Price")

fig, ax = plt.subplots(figsize=(7,5))

ax.scatter(
    data['Open'],
    data['Close'],
    color='blue',
    label='Actual Data'
)

m = LinearRegression()
m.fit(data[['Open']], data['Close'])

line = m.predict(data[['Open']])

ax.plot(
    data['Open'],
    line,
    color='red',
    label='Regression Line'
)

ax.set_title("Open Price vs Close Price")
ax.set_xlabel("Open Price")
ax.set_ylabel("Close Price")
ax.grid(True)
ax.legend()

st.pyplot(fig)