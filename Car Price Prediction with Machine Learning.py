import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv(r"C:\car data.csv")

print("\n===== COLUMNS IN DATA =====")
print(data.columns)

print("\n===== FIRST 5 ROWS =====")
print(data.head())

data.drop_duplicates(inplace=True)

data = data.dropna()

print("\n===== BASIC STATISTICS =====")
print(data.describe())

plt.figure(figsize=(7,5))
sns.histplot(data["Selling_Price"], bins=30, kde=True, color='skyblue')
plt.title("Car Selling Price Distribution")
plt.xlabel("Selling Price (in lakhs)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

plt.figure(figsize=(7,5))
sns.scatterplot(x="Year", y="Selling_Price", data=data, color="green")
plt.title("Selling Price vs Manufacturing Year")
plt.xlabel("Year")
plt.ylabel("Selling Price")
plt.tight_layout()
plt.show()

categorical_cols = data.select_dtypes(include=['object']).columns
print("\nCategorical Columns:", list(categorical_cols))

le = LabelEncoder()
for col in categorical_cols:
    data[col] = le.fit_transform(data[col])

# Check encoded data
print("\n===== ENCODED DATA SAMPLE =====")
print(data.head())

X = data.drop(columns=['Selling_Price'])
y = data['Selling_Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.2f}")

plt.figure(figsize=(7,5))
sns.scatterplot(x=y_test, y=y_pred, color="orange")
plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Actual vs Predicted Car Prices")
plt.tight_layout()
plt.show()

sample = X_test.iloc[0].values.reshape(1, -1)
predicted_price = model.predict(sample)
print("\nPredicted Selling Price for Sample Car:", round(predicted_price[0], 2))
print("\n Car Price Prediction Completed Successfully!")
