# %% [markdown]
# # Make Data Count: Data Citation Classification with SciBERT

# %%
import os
import re
import random
import pandas as pd
from tqdm import tqdm
from bs4 import BeautifulSoup
from pathlib import Path

import torch
from datasets import Dataset, load_metric
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)

# %%
# Load train_labels.csv
labels_df = pd.read_csv("train_labels.csv")
labels_df['label'] = labels_df['type'].map({'Primary': 0, 'Secondary': 1})

# %%
# Helper to normalize DOIs
def normalize_doi(doi):
   if doi.startswith("http"):
      return doi
   elif doi.startswith("10."):
      return "https://doi.org/" + doi
   return doi

# %%
# Extract text windows from XML files
def extract_windows(xml_path, dataset_ids, window_size=100):
   with open(xml_path, "r", encoding="utf8") as f:
      soup = BeautifulSoup(f.read(), "lxml")

   full_text = soup.get_text(separator=" ")
   full_text = re.sub(r"\s+", " ", full_text)

   samples = []
   for dataset_id in dataset_ids:
      pattern = re.escape(dataset_id)
      for match in re.finditer(pattern, full_text, flags=re.IGNORECASE):
         start = max(0, match.start() - window_size)
         end = min(len(full_text), match.end() + window_size)
         text = full_text[start:end]
         samples.append((text, dataset_id))
   return samples

# %%
# Build positive and negative samples
train_dir = Path("train/XML")
texts, labels, dataset_ids, article_ids = [], [], [], []

for _, row in tqdm(labels_df.iterrows(), total=len(labels_df)):
   article_id = row["article_id"]
   dataset_id = row["dataset_id"]
   label = row["label"]
   xml_path = train_dir / f"{article_id}.xml"

   if not xml_path.exists(): continue

   pos_windows = extract_windows(xml_path, [dataset_id])
   texts += [w[0] for w in pos_windows]
   labels += [label] * len(pos_windows)
   dataset_ids += [dataset_id] * len(pos_windows)
   article_ids += [article_id] * len(pos_windows)

   # Negative sampling from the same article
   neg_windows = extract_windows(xml_path, ["data", "dataset", "accession", "GSE", "DOI"])
   for text, dsid in neg_windows:
      if dsid != dataset_id and random.random() < 0.05:
         texts.append(text)
         labels.append(2)  # 'None' class
         dataset_ids.append(dsid)
         article_ids.append(article_id)

# %%
# Convert to Hugging Face Dataset
df = pd.DataFrame({
   "text": texts,
   "label": labels,
   "dataset_id": dataset_ids,
   "article_id": article_ids
})
train_df, val_df = train_test_split(df, test_size=0.1, stratify=df["label"], random_state=42)
ds_train = Dataset.from_pandas(train_df.reset_index(drop=True))
ds_val = Dataset.from_pandas(val_df.reset_index(drop=True))

# %%
# Tokenizer
model_ckpt = "allenai/scibert_scivocab_uncased"
tokenizer = AutoTokenizer.from_pretrained(model_ckpt)

def tokenize_fn(example):
   return tokenizer(example["text"], truncation=True, padding=True)

ds_train = ds_train.map(tokenize_fn, batched=True)
ds_val = ds_val.map(tokenize_fn, batched=True)

# %%
# Model
model = AutoModelForSequenceClassification.from_pretrained(model_ckpt, num_labels=3)

# %%
# Metrics
metric = load_metric("f1")

def compute_metrics(eval_pred):
   logits, labels = eval_pred
   preds = logits.argmax(axis=-1)
   return metric.compute(predictions=preds, references=labels, average="macro")

# %%
# Trainer setup
args = TrainingArguments(
   output_dir="scibert-mdc",
   evaluation_strategy="epoch",
   save_strategy="epoch",
   learning_rate=2e-5,
   per_device_train_batch_size=16,
   per_device_eval_batch_size=16,
   num_train_epochs=4,
   weight_decay=0.01,
   load_best_model_at_end=True,
   metric_for_best_model="f1"
)

trainer = Trainer(
   model=model,
   args=args,
   train_dataset=ds_train,
   eval_dataset=ds_val,
   tokenizer=tokenizer,
   data_collator=DataCollatorWithPadding(tokenizer),
   compute_metrics=compute_metrics
)

# %%
# Train the model
trainer.train()

# %%
# Inference on test set
test_dir = Path("test/XML")
submission_rows = []

model.eval()
for xml_path in tqdm(test_dir.glob("*.xml")):
   article_id = xml_path.stem
   text = open(xml_path, "r", encoding="utf8").read()
   soup = BeautifulSoup(text, "lxml")
   full_text = re.sub(r"\s+", " ", soup.get_text(" "))

   matches = list(re.finditer(r"(https?://doi\.org/\S+|GSE\d+|E-MTAB-\d+|PRJ\w+|\bCHEMBL\d+\b|\bpdb\s+\w+\b)", full_text, flags=re.I))
   unique_preds = set()

   for match in matches:
      span = full_text[max(0, match.start() - 100):match.end() + 100]
      tokens = tokenizer(span, return_tensors="pt", truncation=True)
      with torch.no_grad():
         output = model(**tokens)
         pred = output.logits.argmax(dim=1).item()
         if pred < 2:
            dataset_id = match.group(0).strip().replace(" ", "")
            if dataset_id.lower().startswith("10."):
               dataset_id = "https://doi.org/" + dataset_id
            elif dataset_id.startswith("http"):
               dataset_id = dataset_id
            unique_preds.add((article_id, dataset_id, "Primary" if pred == 0 else "Secondary"))

   for idx, (aid, dsid, t) in enumerate(unique_preds):
      submission_rows.append([None, aid, dsid, t])

# %%
# Final submission
sub_df = pd.DataFrame(submission_rows, columns=["row_id", "article_id", "dataset_id", "type"])
sub_df = sub_df.reset_index(drop=True)
sub_df["row_id"] = sub_df.index
sub_df.to_csv("submission.csv", index=False)
sub_df.head()
