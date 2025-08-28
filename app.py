import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.title("🎓 Student Pass/Fail Prediction")

# --- Load CSV ---
uploaded = st.file_uploader("Upload students.csv", type="csv")
if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    st.warning("Please upload students.csv to continue.")
    st.stop()

# Normalize headers just in case
df.columns = df.columns.str.strip()

st.subheader("Dataset Preview")
st.dataframe(df.head())

# --- Create target variable ---
if "G3" not in df.columns:
    st.error("CSV must contain a G3 column for final grades.")
    st.stop()

df["pass"] = (df["G3"] >= 10).astype(int)

# --- Prepare features ---
X = df.drop(columns=["G3", "pass", "school", "sex"])  # keep numeric only
y = df["pass"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- Train model ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# --- Evaluate ---
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
st.metric("Model Accuracy", f"{acc:.2f}")

# --- Show pass/fail distribution ---
st.subheader("Pass vs Fail Count")
counts = df["pass"].value_counts().rename({0: "Fail", 1: "Pass"})
st.bar_chart(counts)

# --- Predict manually ---
st.subheader("Try a Prediction")
inputs = {}
for col in X.columns:
    val = st.number_input(
        f"{col}", float(X[col].min()), float(X[col].max()), float(X[col].median())
    )
    inputs[col] = val

if st.button("Predict"):
    sample = pd.DataFrame([inputs])
    sample_scaled = scaler.transform(sample)
    pred = model.predict(sample_scaled)[0]
    label = "Pass ✅" if pred == 1 else "Fail ❌"
    st.success(f"Prediction: **{label}**")
