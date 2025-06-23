# %%
import pandas as pd
import numpy as np
import random
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from xgboost import XGBClassifier

# %%
def set_seed(seed=42):
   random.seed(seed)
   np.random.seed(seed)
   os.environ["PYTHONHASHSEED"] = str(seed)

set_seed(42)

# %%
# Read data
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# Encode categorical features
for col in train.select_dtypes(include=['object']).columns:
   if col != "Fertilizer Name":
      le = LabelEncoder()
      train[col] = le.fit_transform(train[col].astype(str))
      test[col] = le.transform(test[col].astype(str))

# Encode target
target_le = LabelEncoder()
train["Fertilizer Name"] = target_le.fit_transform(train["Fertilizer Name"])

X = train.drop(columns=["Fertilizer Name"])
y = train["Fertilizer Name"]

# %%
# XGBoost Classifier
xgb_clf = XGBClassifier(
   objective='multi:softprob',
   use_label_encoder=False,
   eval_metric='mlogloss',
   num_class=len(np.unique(y)),
   n_jobs=-1,
   random_state=42
)

# Hyperparameter search space
param_dist = {
   'n_estimators': [100, 200, 300],
   'max_depth': [3, 5, 7, 9],
   'learning_rate': [0.01, 0.05, 0.1, 0.2],
   'subsample': [0.6, 0.8, 1.0],
   'colsample_bytree': [0.6, 0.8, 1.0],
   'gamma': [0, 1, 5],
   'reg_alpha': [0, 0.1, 1],
   'reg_lambda': [1, 5, 10]
}

# %%
# 5-fold Stratified CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Randomized search
search = RandomizedSearchCV(
   estimator=xgb_clf,
   param_distributions=param_dist,
   n_iter=30,
   scoring='neg_log_loss',
   n_jobs=-1,
   cv=cv,
   verbose=1,
   random_state=42
)

# %%
search.fit(X, y)

print("Best Parameters:", search.best_params_)
print("Best Score (negative log loss):", search.best_score_)

# %%
# Retrain best model on full data
best_model = search.best_estimator_
best_model.fit(X, y)

# %%
# Predict top-3 on test set
probs = best_model.predict_proba(test.drop(columns=["id"]))
top3_idx = np.argsort(-probs, axis=1)[:, :3]
top3_labels = [target_le.inverse_transform(row) for row in top3_idx]

# Submission
submission = pd.DataFrame({
   "id": test["id"],
   "Fertilizer Name": [" ".join(preds) for preds in top3_labels]
})
submission.to_csv("submission.csv", index=False)
print("submission.csv saved")
