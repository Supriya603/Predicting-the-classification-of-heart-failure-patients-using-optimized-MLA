import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


# Load Dataset
df = pd.read_csv("static/dataset/heart.csv")

# Features and Target
X = df.drop("DEATH_EVENT", axis=1)
y = df["DEATH_EVENT"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Dictionary of Algorithms
models = {

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Decision Tree": DecisionTreeClassifier(),

    "Random Forest": RandomForestClassifier(n_estimators=200),

    "KNN": KNeighborsClassifier(n_neighbors=5),

    "SVM": SVC()
}

accuracy_results = {}

best_accuracy = 0
best_model = None
best_model_name = ""


# Train Each Model
for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    accuracy_results[name] = acc

    print(name, "Accuracy:", acc)

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_model_name = name
        best_pred = y_pred


# Save Best Model
joblib.dump(best_model, "model.pkl")

print("Best Model:", best_model_name)
print("Best Accuracy:", best_accuracy)


# Confusion Matrix
cm = confusion_matrix(y_test, best_pred)

plt.figure(figsize=(6,4))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Confusion Matrix - " + best_model_name)
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("static/results/confusion_matrix.png")

plt.close()


# Accuracy Comparison Graph
names = list(accuracy_results.keys())
values = list(accuracy_results.values())

plt.figure(figsize=(8,5))

plt.bar(names, values)

plt.title("Algorithm Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xlabel("Algorithms")

plt.xticks(rotation=30)

plt.savefig("static/results/accuracy_graph.png")

plt.close()