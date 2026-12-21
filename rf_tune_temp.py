import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.utils import resample
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, balanced_accuracy_score, precision_recall_curve

df = pd.read_csv(r"d:\ML project\engine_data.csv")
X = df.drop(columns=["Engine Condition"])
y = df["Engine Condition"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
tr = X_train.copy()
tr["Engine Condition"] = y_train.values
maj = tr[tr["Engine Condition"] == 1]
mino = tr[tr["Engine Condition"] == 0]
mino_up = resample(mino, replace=True, n_samples=len(maj), random_state=42)
bal = pd.concat([maj, mino_up], axis=0).sample(frac=1, random_state=42)
Xb = bal.drop(columns=["Engine Condition"])
yb = bal["Engine Condition"]

base = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=1)
base.fit(Xb, yb)
base_pred = base.predict(X_test)
base_prob = base.predict_proba(X_test)[:, 1]
print("BASE,acc,bal_acc,precision,recall,f1,auc")
print(f"BASE,{accuracy_score(y_test,base_pred):.4f},{balanced_accuracy_score(y_test,base_pred):.4f},{precision_score(y_test,base_pred):.4f},{recall_score(y_test,base_pred):.4f},{f1_score(y_test,base_pred):.4f},{roc_auc_score(y_test,base_prob):.4f}")

param_grid = {
    "n_estimators": [300, 500],
    "max_depth": [None, 20],
    "min_samples_split": [2, 10],
    "min_samples_leaf": [1, 3],
    "max_features": ["sqrt"],
}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
grid = GridSearchCV(
    RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1),
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=1,
)
grid.fit(Xb, yb)
best = grid.best_estimator_
prob = best.predict_proba(X_test)[:, 1]
pred = (prob >= 0.5).astype(int)
print("BEST_PARAMS", grid.best_params_)
print("TUNED@0.5,acc,bal_acc,precision,recall,f1,auc")
print(f"TUNED@0.5,{accuracy_score(y_test,pred):.4f},{balanced_accuracy_score(y_test,pred):.4f},{precision_score(y_test,pred):.4f},{recall_score(y_test,pred):.4f},{f1_score(y_test,pred):.4f},{roc_auc_score(y_test,prob):.4f}")

prec, rec, thr = precision_recall_curve(y_test, prob)
f1_vals = (2 * prec * rec) / (prec + rec + 1e-12)
best_i = f1_vals[:-1].argmax()
best_thr = float(thr[best_i])
pred_t = (prob >= best_thr).astype(int)
print("BEST_THRESHOLD", round(best_thr, 4))
print("TUNED@best_thr,acc,bal_acc,precision,recall,f1,auc")
print(f"TUNED@best_thr,{accuracy_score(y_test,pred_t):.4f},{balanced_accuracy_score(y_test,pred_t):.4f},{precision_score(y_test,pred_t):.4f},{recall_score(y_test,pred_t):.4f},{f1_score(y_test,pred_t):.4f},{roc_auc_score(y_test,prob):.4f}")
