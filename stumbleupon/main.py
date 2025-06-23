# %%
import pandas as pd
import numpy as np
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack, csr_matrix
import optuna
import random
import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Set seed for reproducibility
def set_seed(seed):
   random.seed(seed)
   np.random.seed(seed)
   os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

# %%
# Load Data
train = pd.read_csv('train.tsv', sep='\t')
test = pd.read_csv('test.tsv', sep='\t')

# Replace '?' and fill NaN
train.replace('?', np.nan, inplace=True)
test.replace('?', np.nan, inplace=True)
train.fillna(0, inplace=True)
test.fillna(0, inplace=True)

# Extract text
def extract_text(bp):
   try:
      b = json.loads(bp)
      return b.get('title', '') + ' ' + b.get('body', '') + ' ' + b.get('url', '')
   except:
      return ''

train['text'] = train['boilerplate'].apply(extract_text)
test['text'] = test['boilerplate'].apply(extract_text)

y = train['label']

# %%
# Define objective
def objective(trial):
   # TF-IDF params
   max_features = trial.suggest_int("max_features", 3000, 15000, step=1000)
   ngram_range = trial.suggest_categorical("ngram_range", [(1,1), (1,2), (1,3)])
   min_df = trial.suggest_int("min_df", 1, 5)
   max_df = trial.suggest_float("max_df", 0.7, 1.0)

   tfidf = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range,
                           min_df=min_df, max_df=max_df)
   X_text_train = tfidf.fit_transform(train['text'])
   X_text_train = X_text_train.tocsr()

   # Logistic Regression params
   penalty_solver_options = [
      ("l2", "lbfgs"),
      ("l2", "liblinear"),
      ("l2", "saga"),
      ("l2", "newton-cg"),
      ("l2", "sag"),
      ("l1", "liblinear"),
      ("l1", "saga"),
      ("elasticnet", "saga"),
      (None, "lbfgs"),
      (None, "saga"),
      (None, "newton-cg"),
   ]
   penalty, solver = trial.suggest_categorical("penalty_solver", penalty_solver_options)
   C = trial.suggest_float("C", 1e-4, 100.0, log=True)
   max_iter = trial.suggest_int("max_iter", 100, 2000)
   class_weight = trial.suggest_categorical("class_weight", [None, "balanced"])
   l1_ratio = None
   if penalty == "elasticnet":
      l1_ratio = trial.suggest_float("l1_ratio", 0.0, 1.0)

   model = LogisticRegression(
      penalty=penalty,
      solver=solver,
      C=C,
      max_iter=max_iter,
      class_weight=class_weight,
      l1_ratio=l1_ratio,
      random_state=42
   )

   # CV
   skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
   oof_preds = np.zeros(len(y))
   for train_idx, val_idx in skf.split(X_text_train, y):
      X_tr, X_val = X_text_train[train_idx], X_text_train[val_idx]
      y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
      model.fit(X_tr, y_tr)
      val_preds = model.predict_proba(X_val)[:, 1]
      oof_preds[val_idx] = val_preds

   return roc_auc_score(y, oof_preds)

# Run optimization
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=60)

print("Best AUC:", study.best_value)
print("Best Params:", study.best_params)

# %%
# === Rebuild TF-IDF with best params ===
best = study.best_params

# Unpack ngram_range safely (since it's a tuple)
ngram_range = best["ngram_range"] if "ngram_range" in best else (1,1)

tfidf = TfidfVectorizer(
   max_features=best["max_features"],
   ngram_range=ngram_range,
   min_df=best["min_df"],
   max_df=best["max_df"]
)

X_text_train = tfidf.fit_transform(train['text']).tocsr()
X_text_test = tfidf.transform(test['text']).tocsr()

# === Build final model ===
penalty, solver = best["penalty_solver"]
l1_ratio = best.get("l1_ratio", None)

final_model = LogisticRegression(
   penalty=penalty,
   solver=solver,
   C=best["C"],
   max_iter=best["max_iter"],
   class_weight=best["class_weight"],
   l1_ratio=l1_ratio,
   random_state=42
)

# %%
# === 5-Fold CV & Ensemble Test Predictions ===
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(y))
test_preds = np.zeros(X_text_test.shape[0])

for fold, (train_idx, val_idx) in enumerate(skf.split(X_text_train, y)):
   print(f"Fold {fold + 1}")
   X_tr, X_val = X_text_train[train_idx], X_text_train[val_idx]
   y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

   final_model.fit(X_tr, y_tr)
   val_preds = final_model.predict_proba(X_val)[:, 1]
   oof_preds[val_idx] = val_preds
   test_preds += final_model.predict_proba(X_text_test)[:, 1] / skf.n_splits
   print("Fold AUC:", roc_auc_score(y_val, val_preds))

print("CV AUC:", roc_auc_score(y, oof_preds))

# === Save submission ===
submission = pd.DataFrame({
   'urlid': test['urlid'],
   'label': test_preds
})
submission.to_csv('submission.csv', index=False)
print("Saved submission.csv")
