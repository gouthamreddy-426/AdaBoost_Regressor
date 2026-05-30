import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor

# Load Dataset
df = pd.read_csv("data/creator_revenue.csv")

# Features
X = df[
    [
        "subscribers",
        "monthly_views",
        "engagement_rate",
        "uploads_per_month",
        "experience_years"
    ]
]

# Target
y = df["revenue"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

# Base Learner
base_model = DecisionTreeRegressor(max_depth=4)

# AdaBoost
model = AdaBoostRegressor(
    estimator=base_model,
    n_estimators=150,
    learning_rate=0.1,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# Save
pickle.dump(
    model,
    open("models/adaboost_model.pkl", "wb")
)

pickle.dump(
    scaler,
    open("models/scaler.pkl", "wb")
)

print("AdaBoost Regressor Saved Successfully")