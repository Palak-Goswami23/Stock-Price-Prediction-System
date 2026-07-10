import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load Dataset
data = pd.read_csv("StockPrice.csv")

# Inputs
X = data[['Open', 'High', 'Low', 'Volume']]

# Output
y = data['Close']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = r2_score(y_test, y_pred)

print("R2 Score :", accuracy)

# Save Model
pickle.dump(model, open("stock_model.pkl", "wb"))

print("Model Saved Successfully")