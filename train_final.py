import pickle
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train = train["revenue"].values
y_test = test["revenue"].values

cat_cols = ["month", "visitortype", "operatingsystems", "browser", "region", "traffictype"]
num_cols = [c for c in train.columns if c not in cat_cols + ["revenue"]]

def prepare(df):
    d = df[num_cols].copy()
    for c in cat_cols:
        d[c] = df[c].astype(str)
    return d.to_dict(orient="records")

X_train = prepare(train)
X_test = prepare(test)

pipelines = {
    "LogisticRegression": Pipeline([
        ("dv", DictVectorizer(sparse=False)),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ]),
    "RandomForest": Pipeline([
        ("dv", DictVectorizer(sparse=False)),
        ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                         class_weight="balanced", random_state=42, n_jobs=-1)),
    ]),
    "GradientBoosting": Pipeline([
        ("dv", DictVectorizer(sparse=False)),
        ("model", GradientBoostingClassifier(random_state=42)),
    ]),
}

best_name, best_auc, best_pipe = None, 0.0, None
for name, pipe in pipelines.items():
    pipe.fit(X_train, y_train)
    auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
    print(f"{name:8s} AUC={auc:.4f}")
    if auc > best_auc:
        best_name, best_auc, best_pipe = name, auc, pipe

print("best model: ", best_name, round(best_auc, 4))
with open("model.bin", "wb") as f:
    pickle.dump((best_pipe, cat_cols, num_cols), f)
print("save in model.bin")
