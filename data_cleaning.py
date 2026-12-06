import pandas as pd
generation = pd.read_csv("Plant_1_Generation_Data.csv")
weather = pd.read_csv("Plant_1_Weather_Sensor_Data.csv")

print("Generation Dataset:")
print(generation.head())

print("\nWeather Dataset:")
print(weather.head())

print("\n--- Generation Dataset Information ---")
print(generation.info())

print("\n--- Weather Dataset Information ---")
print(weather.info())

print("\nGeneration Shape:", generation.shape)
print("Weather Shape:", weather.shape)

print("\n--- Missing Values in Generation ---")
print(generation.isnull().sum())

print("\n--- Missing Values in Weather ---")
print(weather.isnull().sum())

print("\n--- Duplicate Records ---")

print("Generation Duplicates:",
      generation.duplicated().sum())

print("Weather Duplicates:",
      weather.duplicated().sum())


generation['DATE_TIME'] = pd.to_datetime(
    generation['DATE_TIME'],
    format='%d-%m-%Y %H:%M'
)

weather['DATE_TIME'] = pd.to_datetime(
    weather['DATE_TIME'],
    format='%Y-%m-%d %H:%M:%S'
)

print("\nDate Conversion Successful!")

print("Generation Date Type:",
      generation['DATE_TIME'].dtype)

print("Weather Date Type:",
      weather['DATE_TIME'].dtype)
print("\n--- Updated Data Types ---")

print(generation.dtypes)
print(weather.dtypes)

generation.to_csv(
    "Plant_1_Generation_Cleaned.csv",
    index=False
)

weather.to_csv(
    "Plant_1_Weather_Cleaned.csv",
    index=False
)

print("\nCleaned datasets saved successfully!")


columns = [
    'DC_POWER',
    'AC_POWER',
    'DAILY_YIELD',
    'TOTAL_YIELD'
]

print("\n--- Generation Data Outliers ---")

for col in columns:
    Q1 = generation[col].quantile(0.25)
    Q3 = generation[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = generation[
        (generation[col] < lower) |
        (generation[col] > upper)
    ]

    print(col, "Outliers:", len(outliers))


weather_columns = [
    'AMBIENT_TEMPERATURE',
    'MODULE_TEMPERATURE',
    'IRRADIATION'
]

print("\n--- Weather Data Outliers ---")

for col in weather_columns:
    Q1 = weather[col].quantile(0.25)
    Q3 = weather[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = weather[
        (weather[col] < lower) |
        (weather[col] > upper)
    ]

    print(col, "Outliers:", len(outliers))

Q1 = weather['IRRADIATION'].quantile(0.25)
Q3 = weather['IRRADIATION'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = weather[
    (weather['IRRADIATION'] < lower) |
    (weather['IRRADIATION'] > upper)
]

print("\nIRRADIATION Outlier Records:")
print(outliers[['DATE_TIME', 'IRRADIATION']])

# Merge Generation and Weather datasets

merged_data = pd.merge(
    generation,
    weather,
    on=['DATE_TIME', 'PLANT_ID'],
    how='inner'
)

print("\n--- Merged Dataset ---")
print(merged_data.head())

print("\nMerged Dataset Shape:")
print(merged_data.shape)

merged_data.to_csv(
    "Plant_1_Merged_Cleaned.csv",
    index=False
)

print("\nMerged dataset saved successfully!")
import pandas as pd

data = pd.read_csv(
    "Plant_1_Merged_Cleaned.csv",
    parse_dates=["DATE_TIME"]
)


data["HOUR"] = data["DATE_TIME"].dt.hour
data["MONTH"] = data["DATE_TIME"].dt.month

# Select input features
X = data[[
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "IRRADIATION",
    "HOUR",
    "MONTH"
]]


Y = data["AC_POWER"]

print("Selected Features:")
print(X.head())

print("\nTarget Column:")
print(Y.head())

print("\nFeatures Shape:", X.shape)
print("Target Shape:", Y.shape)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training Data Shape:", X_train_scaled.shape)
print("Testing Data Shape:", X_test_scaled.shape)

print("\nFeature Scaling Completed Successfully!")
from sklearn.linear_model import LinearRegression


X_simple_train = X_train[["IRRADIATION"]]
X_simple_test = X_test[["IRRADIATION"]]

simple_model = LinearRegression()

simple_model.fit(X_simple_train, Y_train)


simple_predictions = simple_model.predict(X_simple_test)

print("Simple Linear Regression Trained Successfully!")
print("Coefficient:", simple_model.coef_)
print("Intercept:", simple_model.intercept_)
print("First 5 Predictions:", simple_predictions[:5])
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

r2_simple = r2_score(Y_test, simple_predictions)
mae = mean_absolute_error(Y_test, simple_predictions)
mse = mean_squared_error(Y_test, simple_predictions)
rmse = np.sqrt(mse)

print("\nSimple Linear Regression Results")
print("R2 Score:", r2_simple)
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)

from sklearn.linear_model import LinearRegression

multiple_model = LinearRegression()

multiple_model.fit(X_train_scaled, Y_train)

multiple_predictions = multiple_model.predict(X_test_scaled)

print("\nMultiple Linear Regression Trained Successfully!")
print("Coefficients:", multiple_model.coef_)
print("Intercept:", multiple_model.intercept_)
print("First 5 Predictions:", multiple_predictions[:5])
# Multiple Linear Regression Evaluation

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

r2_multiple = r2_score(Y_test, multiple_predictions)
mae_multi = mean_absolute_error(Y_test, multiple_predictions)
mse_multi = mean_squared_error(Y_test, multiple_predictions)
rmse_multi = np.sqrt(mse_multi)

print("\nMultiple Linear Regression Results")
print("R2 Score:", r2_multiple)
print("MAE:", mae_multi)
print("MSE:", mse_multi)
print("RMSE:", rmse_multi)
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Create Polynomial Features
poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

# Create and train model
poly_model = LinearRegression()
poly_model.fit(X_train_poly, Y_train)

# Make predictions
poly_predictions = poly_model.predict(X_test_poly)

print("\nPolynomial Regression (Degree 2) Trained Successfully!")
print("First 5 Predictions:", poly_predictions[:5])
# Polynomial Regression Evaluation

r2_poly = r2_score(Y_test, poly_predictions)
mae_poly = mean_absolute_error(Y_test, poly_predictions)
mse_poly = mean_squared_error(Y_test, poly_predictions)
rmse_poly = np.sqrt(mse_poly)

print("\nPolynomial Regression Results")
print("R2 Score:", r2_poly)
print("MAE:", mae_poly)
print("MSE:", mse_poly)
print("RMSE:", rmse_poly)
from sklearn.linear_model import Ridge

# Create Ridge model
ridge_model = Ridge(alpha=1.0)

# Train model
ridge_model.fit(X_train_scaled, Y_train)

# Make predictions
ridge_predictions = ridge_model.predict(X_test_scaled)

print("\nRidge Regression Trained Successfully!")
print("First 5 Predictions:", ridge_predictions[:5])
# Ridge Regression Evaluation

r2_ridge = r2_score(Y_test, ridge_predictions)
mae_ridge = mean_absolute_error(Y_test, ridge_predictions)
mse_ridge = mean_squared_error(Y_test, ridge_predictions)
rmse_ridge = np.sqrt(mse_ridge)

print("\nRidge Regression Results")
print("R2 Score:", r2_ridge)
print("MAE:", mae_ridge)
print("MSE:", mse_ridge)
print("RMSE:", rmse_ridge)
from sklearn.linear_model import Lasso

# Create Lasso model
lasso_model = Lasso(alpha=1.0)

# Train model
lasso_model.fit(X_train_scaled, Y_train)

# Make predictions
lasso_predictions = lasso_model.predict(X_test_scaled)

print("\nLasso Regression Trained Successfully!")
print("First 5 Predictions:", lasso_predictions[:5])
# Lasso Regression Evaluation

r2_lasso = r2_score(Y_test, lasso_predictions)
mae_lasso = mean_absolute_error(Y_test, lasso_predictions)
mse_lasso = mean_squared_error(Y_test, lasso_predictions)
rmse_lasso = np.sqrt(mse_lasso)

print("\nLasso Regression Results")
print("R2 Score:", r2_lasso)
print("MAE:", mae_lasso)
print("MSE:", mse_lasso)
print("RMSE:", rmse_lasso)


import matplotlib.pyplot as plt

models = [
    "Simple Linear",
    "Multiple Linear",
    "Polynomial",
    "Ridge",
    "Lasso"
]

r2_scores = [
    r2_simple,
    r2_multiple,
    r2_poly,
    r2_ridge,
    r2_lasso
]

plt.figure(figsize=(10, 6))

plt.bar(models, r2_scores)

plt.xlabel("Machine Learning Models")
plt.ylabel("R2 Score")
plt.title("Model Performance Comparison")

plt.ylim(0.95, 1.0)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt

# Actual vs Predicted Graph
plt.figure(figsize=(10, 6))

plt.scatter(Y_test, poly_predictions, alpha=0.5)

plt.xlabel("Actual AC Power")
plt.ylabel("Predicted AC Power")
plt.title("Actual vs Predicted Solar Power Generation")

# Perfect prediction reference line
plt.plot(
    [Y_test.min(), Y_test.max()],
    [Y_test.min(), Y_test.max()],
    'r--'
)

plt.grid(True)
plt.tight_layout()
plt.show()
