
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
project_dir = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(project_dir, 'cleaned_online_retail.csv'))

# Prepare data
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
df['IsCancelled'] = df['IsCancelled'].astype(str).str.lower()

df = df[
    (df['IsCancelled'].isin(['false', '0', 'no'])) &
    (df['InvoiceDate'].notna()) &
    (df['LineAmount'].notna())
].copy()

# Calculate daily revenue
daily = df.groupby(df['InvoiceDate'].dt.date)['LineAmount'].sum().reset_index()
daily.columns = ['Date', 'Revenue']
daily['Date'] = pd.to_datetime(daily['Date'])
daily = daily.sort_values('Date').reset_index(drop=True)

# Create features
daily['DayNumber'] = (daily['Date'] - daily['Date'].min()).dt.days
daily['Month'] = daily['Date'].dt.month.astype(str)
daily['Weekday'] = daily['Date'].dt.day_name()

# Convert categorical features into numerical values
X = pd.get_dummies(
    daily[['DayNumber', 'Month', 'Weekday']],
    columns=['Month', 'Weekday'],
    drop_first=True,
    dtype=int
)
y = daily['Revenue']

# Split data chronologically (80% training, 20% testing)
split = int(len(daily) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# Train regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("R2 Score:", round(r2_score(y_test, y_pred), 3))
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))

# Display coefficients
print("\nRegression Coefficients:")
print("Intercept:", round(float(model.intercept_), 2))

for feature, coef in zip(X.columns, model.coef_):
    print(feature, ":", round(coef, 2))

# Plot actual vs predicted revenue
plt.figure(figsize=(10, 5))
plt.plot(daily['Date'].iloc[split:], y_test, label='Actual Revenue')
plt.plot(daily['Date'].iloc[split:], y_pred, label='Predicted Revenue')
plt.xlabel('Date')
plt.ylabel('Revenue')
plt.title('Actual vs Predicted Daily Revenue')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()