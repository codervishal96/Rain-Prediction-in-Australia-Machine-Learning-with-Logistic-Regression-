"""Same steps as the notebook, packaged as one pipeline and saved to model.joblib."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("weatherAUS.csv")
df = df.drop(columns=["Sunshine", "Evaporation", "Cloud9am", "Cloud3pm"]).dropna()
for c in ["RainToday", "RainTomorrow"]:
    df[c] = df[c].map({"No": 0, "Yes": 1})
month = pd.to_datetime(df.pop("Date")).dt.month

X, y = df.drop(columns="RainTomorrow"), df["RainTomorrow"]
cat = ["Location", "WindGustDir", "WindDir9am", "WindDir3pm"]
num = [c for c in X.columns if c not in cat + ["RainToday"]]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = Pipeline([
    ("prep", ColumnTransformer([("num", StandardScaler(), num),
                                ("cat", OneHotEncoder(drop="first"), cat)],
                               remainder="passthrough")),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
]).fit(X_train, y_train)

pred, prob = model.predict(X_test), model.predict_proba(X_test)[:, 1]
metrics = {"Accuracy": accuracy_score(y_test, pred),
           "Precision (rain)": precision_score(y_test, pred),
           "Recall (rain)": recall_score(y_test, pred),
           "ROC AUC": roc_auc_score(y_test, prob)}

names = model.named_steps["prep"].get_feature_names_out()
coef = pd.Series(model.named_steps["clf"].coef_[0], index=[n.split("__")[1] for n in names])

joblib.dump({
    "model": model,
    "metrics": metrics,
    "confusion": confusion_matrix(y_test, pred),
    "medians": X[num].median().to_dict(),
    "ranges": {c: (float(X[c].min()), float(X[c].max())) for c in num},
    "options": {c: sorted(X[c].unique()) for c in cat},
    "by_location": (df.groupby("Location")["RainTomorrow"].mean() * 100).sort_values(),
    "by_month": df.groupby(month)["RainTomorrow"].mean() * 100,
    "top_coef": coef.loc[coef.abs().sort_values(ascending=False).head(12).index],
}, "model.joblib", compress=3)
print({k: round(v, 4) for k, v in metrics.items()}, confusion_matrix(y_test, pred).tolist())
