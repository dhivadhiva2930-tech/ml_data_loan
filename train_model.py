import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay


# 1. Load dataset
df = pd.read_csv("loan_data.csv")

# 2. Separate input and target
x = df.drop(["loan_status"], axis=1)
y = df["loan_status"]

# 3. Convert text columns into numbers
x = pd.get_dummies(x, drop_first=True)

# 4. Train test split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# 5. Scaling
sc = StandardScaler()
x_train_sc = sc.fit_transform(x_train)
x_test_sc = sc.transform(x_test)

# 6. Decision Tree model
model_dt = DecisionTreeClassifier(random_state=42)
model_dt.fit(x_train_sc, y_train)

# 7. Prediction check
y_pred_dt = model_dt.predict(x_test_sc)

accuracy_dt = accuracy_score(y_test, y_pred_dt)

print("Decision Tree Accuracy:", round(accuracy_dt * 100, 2))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_dt))
print("Classification Report:")
print(classification_report(y_test, y_pred_dt))


# 8. Create folders
os.makedirs("model", exist_ok=True)
os.makedirs("plots", exist_ok=True)


# 9. Save model, scaler, columns in pickle
with open("model/loan_dt_model.pkl", "wb") as file:
    pickle.dump({
        "model": model_dt,
        "scaler": sc,
        "columns": x.columns.tolist()
    }, file)

print("Pickle file created successfully: model/loan_dt_model.pkl")


# ==============================
# MATPLOTLIB VISUALIZATION PART
# ==============================

# 10. Confusion Matrix Plot
cm = confusion_matrix(y_test, y_pred_dt)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model_dt.classes_
)

display.plot()
plt.title("Decision Tree Confusion Matrix")
plt.savefig("plots/confusion_matrix.png")
plt.show()


# 11. Feature Importance Plot
feature_importance = pd.Series(
    model_dt.feature_importances_,
    index=x.columns
)

top_features = feature_importance.sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 6))
top_features.plot(kind="bar")
plt.title("Top 10 Important Features - Decision Tree")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("plots/feature_importance.png")
plt.show()


# 12. Decision Tree Plot
plt.figure(figsize=(22, 12))

plot_tree(
    model_dt,
    feature_names=x.columns,
    class_names=[str(cls) for cls in model_dt.classes_],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8
)

plt.title("Decision Tree Visualization - Max Depth 3")
plt.savefig("plots/decision_tree.png")
plt.show()