
import pandas as pd

# Load merged cleaned dataset
data = pd.read_csv("Plant_1_Merged_Cleaned.csv")

# Convert DATE_TIME into datetime format
data["DATE_TIME"] = pd.to_datetime(data["DATE_TIME"])

# Create new features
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

# Select target variable
y = data["AC_POWER"]

# Display selected features
print("Input Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)

# Train-Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
print("Training Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)
