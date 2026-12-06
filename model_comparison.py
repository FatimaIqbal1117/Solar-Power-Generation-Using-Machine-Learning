import matplotlib.pyplot as plt
models = [
    "Simple Linear",
    "Multiple Linear",
    "Polynomial",
    "Ridge",
    "Lasso"
]
r2_scores = [
    0.9799517498,
    0.9801322966,
    0.9830447194,
    0.9801314724,
    0.9801103365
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
best_model = "Polynomial Regression"
best_r2_score = max(r2_scores)
print("\n--- Final Selected Model ---")
print("Best Model:", best_model)
print("R2 Score:", best_r2_score)
print("Final Model Selected Successfully!")

