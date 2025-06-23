# %%
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import random
import os
import torch

# %%
def seed_everything(seed):
   random.seed(seed)
   os.environ['PYTHONHASHSEED'] = str(seed)
   np.random.seed(seed)
   torch.manual_seed(seed)
   torch.cuda.manual_seed(seed)
   torch.cuda.manual_seed_all(seed)
   torch.backends.cudnn.deterministic = True
   torch.backends.cudnn.benchmark = False

seed_everything(42)

# %%
import pandas as pd

# Load the data
df = pd.read_csv("test_data.csv")

# Subtask 1: textB is not null
subtask1_df = df[df['textB'].notna()].copy()

# Subtask 2: textB is null
subtask2_df = df[df['textB'].isna()].copy()


# %%
subtask1_df.shape, subtask2_df.shape

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Combine textA and textB for fitting the vectorizer
all_texts = pd.concat([subtask1_df['textA'], subtask1_df['textB']]).unique()

# Fit char-level TF-IDF
vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 4))
tfidf_matrix = vectorizer.fit_transform(all_texts)

# Map text to index
text_to_index = {text: i for i, text in enumerate(all_texts)}

# Predict same/different language based on cosine similarity
results = []
for _, row in subtask1_df.iterrows():
   vecA = tfidf_matrix[text_to_index[row['textA']]]
   vecB = tfidf_matrix[text_to_index[row['textB']]]
   similarity = cosine_similarity(vecA, vecB)[0][0]
   same_lang = similarity > 0.2  # Tune this!
   print(similarity)
   results.append({
      "datapointID": row["datapointID"],
      "subtaskID": 1,
      "answer": str(same_lang).lower()
   })

# Save results
submission_df = pd.DataFrame(results)
submission_df.to_csv("submission_subtask1.csv", index=False)


# %%
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans

# === Load Data ===
df = pd.read_csv("test_data.csv")
subtask2_df = df[df['textB'].isna()].copy()
texts = subtask2_df['textA'].tolist()

# === TF-IDF Vectorization (char n-grams) ===
vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 4))
X = vectorizer.fit_transform(texts)

# === Dimensionality Reduction ===
svd = TruncatedSVD(n_components=100, random_state=42)
X_reduced = svd.fit_transform(X)

# === KMeans Clustering ===
kmeans = KMeans(n_clusters=4, random_state=42, n_init='auto')
clusters = kmeans.fit_predict(X_reduced)


# %%
# value count for clusters
cluster_counts = pd.Series(clusters).value_counts()
print(cluster_counts)

# %%

# === Step 1: Extract Cluster 2 Texts ===
cluster_2_indices = np.where(clusters == 2)[0]  # Indices for Cluster 2
cluster_2_texts = [texts[i] for i in cluster_2_indices]

# === Step 2: TF-IDF Vectorization for Cluster 2 ===
vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 4))
X_cluster_2 = vectorizer.fit_transform(cluster_2_texts)

# === Step 3: Apply KMeans to Split Cluster 2 ===
subcluster_model = KMeans(n_clusters=2, random_state=42, n_init='auto')
subcluster_labels = subcluster_model.fit_predict(X_cluster_2)

print(pd.Series(subcluster_labels).value_counts())

# === Step 4: Reassign Cluster 2 based on subclusters ===
# First, assign the original language predictions for Cluster 2
final_clusters = clusters.copy()

# Update the final cluster assignments with subcluster labels
for idx, subcluster_label in zip(cluster_2_indices, subcluster_labels):
    # Reassign: subcluster 0 -> Hure, subcluster 1 -> En Gli (can swap depending on your analysis)
    if subcluster_label == 1:
        final_clusters[idx] = 4  # Assign to Hure (Cluster 4)
    else:
        final_clusters[idx] = 2  # Assign to En Gli (Cluster 2)


# %%
# === Map cluster to language (initial mapping) ===
unique_clusters = sorted(set(final_clusters))
lang_names = ["Hungeleabeen", "Englcrevbeh", "En Gli", "Hungeleabeen", 'Hure']
cluster_to_lang = {cluster: lang_names[i] for i, cluster in enumerate(unique_clusters)}

predicted_langs = [cluster_to_lang[c] for c in final_clusters]

# === Save Subtask 2 submission ===
submission2 = pd.DataFrame({
   "datapointID": subtask2_df["datapointID"],
   "subtaskID": 2,
   "answer": predicted_langs
})
submission2.to_csv("submission_subtask2.csv", index=False)

# === Merge with Subtask 1 submission ===
submission1 = pd.read_csv("submission_subtask1.csv")
merged = pd.concat([submission1, submission2], ignore_index=True)
merged.to_csv("submission_full.csv", index=False)

print("✅ submission_full.csv written using PCA + KMeans.")



