# %% [markdown]
# ## Libraries

# %%
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error

# %% [markdown]
# ## Load Data

# %%
train_df = pd.read_csv("train.csv", encoding="ISO-8859-1")
test_df = pd.read_csv("test.csv", encoding="ISO-8859-1")
desc_df = pd.read_csv("product_descriptions.csv", encoding="ISO-8859-1")

# %% [markdown]
# ## Merge Product Descriptions

# %%
train_df = train_df.merge(desc_df, on="product_uid", how="left")
test_df = test_df.merge(desc_df, on="product_uid", how="left")

# %% [markdown]
# ## Preprocess Text

# %%
def preprocess(df):
   return (
      df["search_term"].fillna("") + " " +
      df["product_title"].fillna("") + " " +
      df["product_description"].fillna("")
   )

train_texts = preprocess(train_df)
test_texts = preprocess(test_df)
y = train_df["relevance"].values

# %% [markdown]
# ## K-Fold Cross Validation with SVR

# %%
kf = KFold(n_splits=5, shuffle=True, random_state=42)
test_preds = np.zeros(len(test_df))
val_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(train_texts)):
   print(f"Fold {fold+1}")
   X_train, X_val = train_texts.iloc[train_idx], train_texts.iloc[val_idx]
   y_train, y_val = y[train_idx], y[val_idx]

   pipeline = Pipeline([
      ('tfidf', TfidfVectorizer(
         max_features=50000,
         ngram_range=(1, 2),
         stop_words='english'
      )),
      ('svr', SVR(kernel='rbf', C=10, epsilon=0.1))
   ])

   pipeline.fit(X_train, y_train)
   val_pred = pipeline.predict(X_val)
   rmse = mean_squared_error(y_val, val_pred, squared=False)
   print(f"  RMSE: {rmse:.4f}")
   val_scores.append(rmse)

   # Predict on test set and average
   test_preds += pipeline.predict(test_texts) / kf.n_splits

# %% [markdown]
# ## Average Validation Score

# %%
print(f"Average RMSE across folds: {np.mean(val_scores):.4f}")

# %% [markdown]
# ## Save Submission

# %%
submission = pd.read_csv("sample_submission.csv", encoding="ISO-8859-1")
submission["relevance"] = np.clip(test_preds, 1.0, 3.0)
submission.to_csv("submission.csv", index=False)
print("submission.csv saved.")
