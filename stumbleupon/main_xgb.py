# %%
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import random, os

# Set seed
def set_seed(seed=42):
   random.seed(seed)
   np.random.seed(seed)
   os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

# %%
# === Load Data ===
train = pd.read_csv('train.tsv', sep='\t')
test = pd.read_csv('test.tsv', sep='\t')

# Replace '?' and fill NaN
train.replace('?', np.nan, inplace=True)
test.replace('?', np.nan, inplace=True)
train.fillna(0, inplace=True)
test.fillna(0, inplace=True)

# %%
# === Select Numerical and Categorical Features ===
exclude_cols = ['url', 'boilerplate', 'text', 'label']
num_cols = [c for c in train.columns if c not in exclude_cols and train[c].dtype in [np.float64, np.int64]]
cat_col = 'alchemy_category'

# Scale numeric features
scaler = StandardScaler()
X_num_train = scaler.fit_transform(train[num_cols])
X_num_test = scaler.transform(test[num_cols])

# One-hot encode 'alchemy_category'
ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)
X_cat_train = ohe.fit_transform(train[[cat_col]])
X_cat_test = ohe.transform(test[[cat_col]])

# Combine features
X_train_all = np.hstack([X_num_train, X_cat_train])
X_test_all = np.hstack([X_num_test, X_cat_test])
y = train['label']

# %%
# === Train XGBoost with 5-Fold CV ===
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(y))
test_preds = np.zeros(len(test))
fold_models = []

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_all, y)):
   print(f"\nFold {fold + 1}")
   X_tr, X_val = X_train_all[train_idx], X_train_all[val_idx]
   y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

   model = XGBClassifier(
      n_estimators=1000,
      learning_rate=0.05,
      max_depth=5,
      subsample=0.8,
      colsample_bytree=0.8,
      reg_alpha=0.1,
      reg_lambda=0.1,
      use_label_encoder=False,
      eval_metric='auc',
      random_state=42,
      verbosity=0
   )

   model.fit(
      X_tr, y_tr,
      eval_set=[(X_val, y_val)],
      early_stopping_rounds=50,
      verbose=100
   )

   val_preds = model.predict_proba(X_val)[:, 1]
   oof_preds[val_idx] = val_preds
   test_preds += model.predict_proba(X_test_all)[:, 1] / skf.n_splits
   print("Fold AUC:", roc_auc_score(y_val, val_preds))
   fold_models.append(model)

# Final CV AUC
print("\nCV AUC:", roc_auc_score(y, oof_preds))

# %%
# === Save Submission ===
submission = pd.DataFrame({
   'urlid': test['urlid'],
   'label': test_preds
})
submission.to_csv('submission_xgb.csv', index=False)
print("Saved submission_xgb.csv")
