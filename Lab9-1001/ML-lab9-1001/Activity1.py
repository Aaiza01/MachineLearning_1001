import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load dataset
df = pd.read_csv("diabetes.csv")

print("Dataset Shape:", df.shape)
print("\nClass Counts:")
print(df["Outcome"].value_counts())

# 2. Separate features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

columns = ["Glucose", "BloodPressure", "SkinThickness",
           "Insulin", "BMI"]

X[columns] = X[columns].replace(0, np.nan)

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Replace missing values using training medians
medians = X_train[columns].median()

X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

# Scale features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Build neural network
def build_model(activation):

    model = Sequential([
        Input(shape=(8,)),
        Dense(16, activation=activation),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model

# 5. Test different activation functions
activations = ["relu", "tanh", "sigmoid", "leaky_relu"]

results = {}

for activation in activations:

    accuracies = []

    for seed in [42, 50, 100]:

        tf.keras.utils.set_random_seed(seed)

        model = build_model(activation)

        model.fit(
            X_train, y_train,
            epochs=50,
            batch_size=32,
            verbose=0
        )

        loss, accuracy = model.evaluate(
            X_test, y_test, verbose=0
        )

        accuracies.append(accuracy)

    results[activation] = np.mean(accuracies)

    print("\nActivation:", activation)
    print("Three Accuracies:", np.round(accuracies, 4))
    print("Average Accuracy:", round(results[activation], 4))

# 6. Draw bar chart
plt.bar(
    results.keys(),
    results.values(),
    color=["blue", "green", "orange", "purple"]
)

plt.title("Activation Functions Comparison")
plt.xlabel("Activation Function")
plt.ylabel("Average Accuracy")
plt.ylim(0, 1)
plt.show()

# Find best activation
best = max(results, key=results.get)

print("\nBest Activation:", best)
print("Best Average Accuracy:", round(results[best], 4))