import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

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


dv = DictVectorizer(sparse=False)
X_train = dv.fit_transform(prepare(train))
X_test = dv.transform(prepare(test))

print("number of features after encoding: ", X_train.shape[1])

models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced",
        random_state=42, n_jobs=-1
    ),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    acc = accuracy_score(y_test, (proba >= 0.5).astype(int))
    print(f"{name:20s} AUC={auc:.4f}  accuracy={acc:.4f}")
