import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
data = pd.read_csv("advertising.csv")

# Features and target
X = data[["TV", "Radio", "Newspaper"]]
y = data["Sales"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Evaluate model
score = r2_score(y_test, y_pred)
print("R2 Score:", score)

# Predict new sales
new_data = pd.DataFrame({
    "TV": [200],
    "Radio": [40],
    "Newspaper": [50]
})

predicted_sales = model.predict(new_data)
print("Predicted Sales:", predicted_sales[0])