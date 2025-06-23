# %%
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, f1_score
import numpy as np
import random
import os

# %%
# Set seed for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)


# %%
# Load training data
train_df = pd.read_csv('train_data.csv')
X = train_df['text']
y = train_df['label']


# %%
# Define the pipeline
pipeline = Pipeline([
   ('tfidf', TfidfVectorizer(stop_words='english')),
   ('clf', LinearSVC(class_weight='balanced', random_state=SEED))
])


# %%
# Define parameter grid
param_grid = {
   'tfidf__ngram_range': [(1, 2)],
   'tfidf__min_df': [1, 2, 5],
   'tfidf__max_df': [0.8, 0.9, 0.95],
   'tfidf__max_features': [10000, 15000, 20000],
   'clf__C': [0.1, 1, 10]
}


# %%
# Macro F1 scorer
f1_scorer = make_scorer(f1_score, average='macro')


# %%
# Grid search
grid = GridSearchCV(pipeline, param_grid, scoring=f1_scorer, cv=5, n_jobs=-1, verbose=3)
grid.fit(X, y)


# %%
# Best result
print(f"Best Macro F1: {grid.best_score_:.4f}")
print("Best Parameters:")
print(grid.best_params_)


# %%
# Load test data
test_df = pd.read_csv('test_data.csv')
subtask1_df = test_df[test_df['subtaskID'] == 1].copy()

# Predict using best model
subtask1_df['answer'] = grid.best_estimator_.predict(subtask1_df['text'])

# Format output
output_sub1 = subtask1_df[['subtaskID', 'ID', 'answer']].rename(columns={'ID': 'datapointID'})
output_sub1.to_csv('output.csv', index=False)


# %%
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# 1. Load test data
test_df = pd.read_csv("test_data.csv")
subtask2_df = test_df[test_df["subtaskID"] == 2].copy()

# 2. Define enriched theme keyword pseudo-documents
themes = {
   "SCIENCE": "experiment research theory biology chemistry physics scientist academic hypothesis data discovery analysis technology laboratory genome evolution publication evidence quantum astronomy mathematics medicine artificial intelligence neuroscience molecular biology simulation clinical trial peer review innovation",
   "BUSINESS": "market economy trade business investment finance company profit revenue income stock shareholder entrepreneur inflation employment startup banking industry consumer capital management CEO advertising branding growth strategy marketing sales currency commerce GDP negotiation partnership corporate budget venture merger acquisition",
   "CRIME": "murder theft assault robbery police criminal investigation suspect victim homicide sentence arrest prison gun violence illegal court evidence jury conviction law enforcement kidnapping fraud terrorism narcotics crime scene forensic burglary corruption indictment shooting stabbing inmate prosecutor",
   "RELIGION": "god faith religion church prayer spiritual christian muslim islamic bible worship temple divine prophet jesus islam sin sacred belief heaven morality blessing religious tradition ceremony ritual priest synagogue sacred scripture blessing fasting holy sermon clergy doctrine monk"
}

theme_names = list(themes.keys())
theme_docs = list(themes.values())

# 3. TF-IDF vectorizer
tfidf = TfidfVectorizer(stop_words="english", max_features=10000, ngram_range=(1,2))
tfidf.fit(subtask2_df["text"].tolist() + theme_docs)

# 4. Transform data
X_test = tfidf.transform(subtask2_df["text"])
theme_vecs = tfidf.transform(theme_docs)  # shape: (4, vocab_size)

# 5. KMeans clustering
kmeans = KMeans(n_clusters=4, random_state=42, n_init="auto")
cluster_labels = kmeans.fit_predict(X_test)
centroids = kmeans.cluster_centers_  # shape: (4, vocab_size)

# 6. Assign cluster → theme
# Measure similarity between each cluster centroid and theme vector
similarity_matrix = cosine_similarity(centroids, theme_vecs)  # shape: (4 clusters, 4 themes)
cluster_to_theme = {
   cluster_idx: theme_names[np.argmax(similarity_matrix[cluster_idx])]
   for cluster_idx in range(4)
}

# 7. Predict theme
subtask2_df["answer"] = [cluster_to_theme[label] for label in cluster_labels]

# 8. Format output
output_sub2 = subtask2_df[["subtaskID", "ID", "answer"]].rename(columns={"ID": "datapointID"})



