"""Train a credit card fraud model. Needs creditcard.csv in this folder."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("creditcard.csv").drop_duplicates()
X, y = df.drop(columns="Class"), df["Class"]

# 60% train, 20% validation (to choose the model), 20% test (to report)
X_train, X_rest, y_train, y_rest = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000)),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=12, class_weight="balanced_subsample",
        n_jobs=-1, random_state=42),
}

scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    scores[name] = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
    print(f"{name}: validation PR-AUC = {scores[name]:.3f}")

best = max(scores, key=scores.get)
model = models[best]
prob = model.predict_proba(X_test)[:, 1]
print(f"\nBest model: {best}")
print(f"Test PR-AUC = {average_precision_score(y_test, prob):.3f}")
print(classification_report(y_test, prob >= 0.5, digits=3))

joblib.dump(model, "model.joblib", compress=3)
test = X_test.assign(Class=y_test)
demo = pd.concat([test[test.Class == 1].head(10), test[test.Class == 0].head(490)])
demo.sample(frac=1, random_state=1).to_csv("sample.csv", index=False)
print("Saved model.joblib and sample.csv")
