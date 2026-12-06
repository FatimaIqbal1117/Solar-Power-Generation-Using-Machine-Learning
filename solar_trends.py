
import pandas as pd
import matplotlib.pyplot as plt

# Load merged cleaned dataset
import os
print(os.listdir())
data = pd.read_csv("Plant_1_Merged_Cleaned.csv")
# Convert date column
data["DATE_TIME"] = pd.to_datetime(data["DATE_TIME"])

# Group data by date
daily_generation = data.groupby(
    data["DATE_TIME"].dt.date
)["AC_POWER"].mean()

# Plot solar power generation trend
plt.figure(figsize=(12, 6))

plt.plot(daily_generation.index, daily_generation.values)

plt.xlabel("Date")
plt.ylabel("Average AC Power")
plt.title("Solar Power Generation Trends")

plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.show()
