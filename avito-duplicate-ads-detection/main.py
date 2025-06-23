# %% [markdown]
#  ## Ad Duplicate Detection with LightGBM (5-Fold, No Leakage)

# %%
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import lightgbm as lgb

nltk.download("stopwords")
russian_stopwords = set(stopwords.words("russian"))
stemmer = SnowballStemmer("russian")


# %%
def clean_text(text):
   if pd.isna(text):
      return ""
   text = re.sub(r"[^\w\s]", " ", text.lower())
   tokens = [stemmer.stem(w) for w in text.split() if w not in russian_stopwords]
   return " ".join(tokens)

tqdm.pandas()


# %%
# Load data
df_pairs = pd.read_csv("ItemPairs_train.csv")
df_info = pd.read_csv("ItemInfo_train.csv")

# Fill and mark missing prices
df_info["price_missing"] = df_info["price"].isna().astype(int)
df_info["price"] = df_info["price"].fillna(-1)

# Clean Russian text
for col in ["title", "description"]:
   df_info[col] = df_info[col].astype(str).progress_apply(clean_text)


# %%
# Merge ad info into pairs
def merge_info(df, df_info):
   df = df.merge(df_info.add_suffix("_1"), left_on="itemID_1", right_on="itemID_1", how="left")
   df = df.merge(df_info.add_suffix("_2"), left_on="itemID_2", right_on="itemID_2", how="left")
   return df

df = merge_info(df_pairs, df_info)


# %%
# Partition ads into groups for CV
all_ids = pd.concat([df["itemID_1"], df["itemID_2"]]).unique()
np.random.seed(42)
np.random.shuffle(all_ids)
id_to_group = {id_: i % 5 for i, id_ in enumerate(all_ids)}

df["group_1"] = df["itemID_1"].map(id_to_group)
df["group_2"] = df["itemID_2"].map(id_to_group)
df = df[df["group_1"] == df["group_2"]].copy()
df["group"] = df["group_1"]
print("Filtered training pairs:", len(df))


# %%
# TF-IDF + SVD for a given column
def tfidf_svd(df, col, n_components=50):
   corpus = pd.concat([df[f"{col}_1"], df[f"{col}_2"]])
   russian_stopwords = stopwords.words("russian")
   tfidf = TfidfVectorizer(
      max_features=10000,
      stop_words=russian_stopwords,
      ngram_range=(1, 2),
      min_df=5,
      max_df=0.9,
      token_pattern=r"(?u)\b\w\w+\b",
   )
   X = tfidf.fit_transform(corpus)
   svd = TruncatedSVD(n_components=n_components, random_state=42)
   X_svd = svd.fit_transform(X)
   A = X_svd[:len(df)]
   B = X_svd[len(df):]
   return np.abs(A - B)

title_feats = tfidf_svd(df, "title")
desc_feats = tfidf_svd(df, "description")


# %%
# Engineered features
def get_engineered_features(df):
   features = pd.DataFrame({
      "price_diff": np.abs(df["price_1"] - df["price_2"]),
      "same_category": (df["categoryID_1"] == df["categoryID_2"]).astype(int),
      "price_missing_1": df["price_missing_1"],
      "price_missing_2": df["price_missing_2"],
   })
   return features

eng_feats = get_engineered_features(df)


# %%
# Prepare features
X = np.hstack([title_feats, desc_feats, eng_feats.values])
y = df["isDuplicate"].values
scaler = StandardScaler()
X = scaler.fit_transform(X)


# %%
# %% [markdown]
# ## Generate Submission Predictions

# %%
# Load test pairs and info
df_test_pairs = pd.read_csv("ItemPairs_test.csv")
df_info_test = pd.read_csv("ItemInfo_test.csv")

# Add price missing and clean text
df_info_test["price_missing"] = df_info_test["price"].isna().astype(int)
df_info_test["price"] = df_info_test["price"].fillna(-1)

for col in ["title", "description"]:
   df_info_test[col] = df_info_test[col].astype(str).progress_apply(clean_text)

# %%
# Merge info
df_test = merge_info(df_test_pairs, df_info_test)

# %%
# Feature extraction on test
title_test = tfidf_svd(df_test, "title")
desc_test = tfidf_svd(df_test, "description")
eng_test = get_engineered_features(df_test)

X_test = np.hstack([title_test, desc_test, eng_test.values])
X_test = scaler.transform(X_test)


# %%
# Cross-validation
test_preds = np.zeros(len(X_test))
oof_preds = np.zeros(len(X))
for fold in range(5):
   train_idx = df["group"] != fold
   val_idx = df["group"] == fold

   X_train, y_train = X[train_idx], y[train_idx]
   X_val, y_val = X[val_idx], y[val_idx]

   print(f"Fold {fold + 1}: train size = {len(X_train)}, val size = {len(X_val)}")

   model = lgb.LGBMClassifier(n_estimators=10000, random_state=42)
   model.fit(
      X_train, y_train,
      eval_set=[(X_val, y_val)],
      eval_metric="auc",
      callbacks=[
         lgb.early_stopping(stopping_rounds=100),
         lgb.log_evaluation(100)
      ]
   )

   oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]
   auc = roc_auc_score(y_val, oof_preds[val_idx])
   test_preds += model.predict_proba(X_test)[:, 1] / 5
   print(f"  Fold AUC: {auc:.4f}")


# %%
print("Overall OOF AUC:", roc_auc_score(y, oof_preds))


# %%
# %%
# Create submission
submission = pd.DataFrame({
   "id": df_test_pairs["id"],
   "probability": test_preds
})

submission.to_csv("submission.csv", index=False)
print("submission.csv saved!")
