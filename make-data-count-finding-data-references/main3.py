# %%
# Install the required packages from the provided dependency file
# !pip install -r /kaggle/input/make-data-count-finding-data-references/dependencies/requirements.txt


# %%
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re, fitz, xml.etree.ElementTree as ET
from pathlib import Path
from tqdm.auto import tqdm


# %%
import random
import numpy as np
import torch

def set_seed(seed: int = 42):
   random.seed(seed)
   np.random.seed(seed)
   torch.manual_seed(seed)
   torch.cuda.manual_seed(seed)
   torch.cuda.manual_seed_all(seed)
   torch.backends.cudnn.deterministic = True
   torch.backends.cudnn.benchmark = False

   # For Hugging Face Transformers Trainer
   try:
      import transformers
      transformers.set_seed(seed)
   except ImportError:
      pass
   

   print(f"✅ Seed set to {seed}")

set_seed(42)


# %%
def extract_text_from_xml(xml_path):
   try:
      tree = ET.parse(xml_path)
      root = tree.getroot()
      return " ".join(elem.text.strip() for elem in root.iter() if elem.text)
   except:
      return ""

def extract_text_from_pdf(pdf_path):
   try:
      doc = fitz.open(pdf_path)
      return "".join([page.get_text() for page in doc])
   except:
      return ""

def load_documents(base_path, split="train"):
   documents = {}
   for xml_file in Path(base_path, split, "XML").glob("*.xml"):
      documents[xml_file.stem] = extract_text_from_xml(xml_file)
   for pdf_file in Path(base_path, split, "PDF").glob("*.pdf"):
      if pdf_file.stem not in documents:
         documents[pdf_file.stem] = extract_text_from_pdf(pdf_file)
   documents = dict(sorted(documents.items()))
   return documents


# %%
ds_prefixes = ['CVCL_D', 'STH', '3.10.180.', 'F6RVJ', 'E-GEOD-', '3.90.1200.', 'NM_', 'NC_017643.', '3.40.630.', 'CAB', 'E-PROT-', '3.90.228.', 'SRP', 'rs', 'SAMN', 'ERR', 'CVCL_KS', 'CVCL_', 'ENSOARG', 'Q96AG', '4k1p', 'MODEL', 'EPI_ISL_', 'P', 'PF', '3.90.226.', '2nrj', 'PRJNA', 'D', 'ENSBTAG', 'HPA', 'SRR', 'IPR', 'GSE', '3.40.50.', 'O', 'BX', 'CP', 'Q', '7nmq', '3.20.20.', 'KX', 'PXD', '5VA', 'ENSMMUT', '3.30.450.', 'K', 'SRX', 'EPI', 'EMPIAR-', 'CHEMBL']

citation_patterns = {
   "doi": r"(?:(?:https?://)?(?:dx\.)?doi\.org/)?(10\.\d{4,9}/[^\s\"']+)",
   "zenodo": r"(?:https?://)?(?:www\.)?zenodo\.org/record/(\d+)\b",
}
for ds_prefix in ds_prefixes:
   citation_patterns[ds_prefix] = re.escape(ds_prefix) + "\d+"

def extract_data_citations(text):
   citations = set()
   for name, pattern in citation_patterns.items():
      for match in re.findall(pattern, text):
         if name == "doi":
            clean_match = match.rstrip(".,;)")
            citations.add(f"https://doi.org/{clean_match}")
         elif name == "zenodo":
            citations.add(f"https://zenodo.org/record/{match}")
         else:
            citations.add(match.strip().rstrip(".,;)"))
   return list(citations)

def get_context(text, citation):
   text = text.lower()
   citation_lower = citation.lower().replace("https://doi.org/", "")
   citation_escaped = re.escape(citation_lower)
   match = re.search(f".{{0,500}}{citation_escaped}.{{0,500}}", text)
   return match.group() if match else text


# %%
class CitationDataset(Dataset):
   def __init__(self, article_ids, contexts, citations, labels, tokenizer, max_len=512):
      self.article_ids = article_ids
      self.contexts = contexts
      self.citations = citations
      self.labels = labels
      self.tokenizer = tokenizer
      self.max_len = max_len

   def __len__(self):
      return len(self.contexts)

   def __getitem__(self, idx):
      encoding = self.tokenizer(
         self.contexts[idx],
         self.citations[idx],
         truncation=True,
         padding='max_length',
         max_length=self.max_len,
         return_tensors='pt'
      )
      item = {k: v.squeeze(0) for k, v in encoding.items()}
      item['labels'] = torch.tensor(self.labels[idx])
      return item


# %%
# base_path = '/kaggle/input/make-data-count-finding-data-references/'
# model_path = '/kaggle/input/scibert/transformers/default/1/'
base_path = ''
model_path = ''


# %%
from sklearn.model_selection import GroupKFold
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(['Primary', 'Secondary', 'Not_A_Citation'])


# %%
documents = load_documents(base_path, "train")
labels_df = pd.read_csv(Path(base_path) / "train_labels.csv").replace("Missing", np.nan).dropna()


# %%
def build_label(df):
   # Build label lookup
   true_labels = {}
   for _, row in df.iterrows():
      true_labels.setdefault(row["article_id"], {})[row["dataset_id"]] = row["type"]

   MAX_N_NOT_A_CITATION = df.shape[0] // 2

   article_ids, contexts, citations, labels = [], [], [], []
   n_not_a_citation = 0
   for article_id, text in tqdm(documents.items()):
      if article_id not in true_labels:
         continue
      found_citations = extract_data_citations(text)
      for citation in found_citations:
         if citation not in true_labels[article_id]:
            # if n_not_a_citation >= MAX_N_NOT_A_CITATION:
            #    continue
            label = "Not_A_Citation"
            n_not_a_citation += 1
         else:
            label = true_labels[article_id][citation]
         article_ids.append(article_id)
         labels.append(label)
         contexts.append(get_context(text, citation))
         citations.append(citation)

   df = pd.DataFrame({
      "Citation": citations,
      "Label": labels,
   })

   for label in ["Primary", "Secondary", "Not_A_Citation"]:
      df_label = df[df["Label"] == label]
      print(f"\n=== Label: {label} ===")
      print(f"Number of samples: {len(df_label)}")
      # display(df_label.head())

   encoded_labels = label_encoder.transform(df["Label"])

   return article_ids, contexts, citations, encoded_labels


# %%
gkf = GroupKFold(n_splits=5)

from sklearn.metrics import f1_score, precision_score, recall_score

def compute_metrics(eval_pred):
   logits, labels = eval_pred
   preds = np.argmax(logits, axis=1)

   tp, fp, fn = 0, 0, 0
   negative_class = label_encoder.transform(["Not_A_Citation"])[0]
   for (p, l) in zip(preds, labels):
      if p == l:
         if p != negative_class:
            tp += 1
      else:
         if p == negative_class:
            fn += 1
         elif l == negative_class:
            fp += 1
         else:
            fp += 1
            fn += 1
   precision = tp / (tp + fp) if (tp + fp) > 0 else 0
   recall = tp / (tp + fn) if (tp + fn) > 0 else 0
   f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
   metrics = {
      "custom_f1": f1,
      "custom_precision": precision,
      "custom_recall": recall,
   }
   print(f"TP: {tp}, FP: {fp}, FN: {fn}")
   print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
   return metrics


for fold, (train_idx, val_idx) in enumerate(gkf.split(labels_df, groups=labels_df["article_id"])):
   print(f"Fold {fold + 1}")
   train_labels = labels_df.iloc[train_idx]
   val_labels = labels_df.iloc[val_idx]
   train_article_ids, train_contexts, train_citations, train_encoded_labels = build_label(train_labels)
   val_article_ids, val_contexts, val_citations, val_encoded_labels = build_label(val_labels)
   model_ckpt = Path(model_path) / "allenai/scibert_scivocab_uncased"

   tokenizer = AutoTokenizer.from_pretrained(model_ckpt)
   train_dataset = CitationDataset(train_article_ids, train_contexts, train_citations, train_encoded_labels, tokenizer)
   val_dataset = CitationDataset(val_article_ids, val_contexts, val_citations, val_encoded_labels, tokenizer)

   model = AutoModelForSequenceClassification.from_pretrained(
      model_ckpt,
      num_labels=3
   )

   output_dir = f"output_fold_{fold + 1}"
   args = TrainingArguments(
      per_device_train_batch_size=32,
      per_device_eval_batch_size=32,
      num_train_epochs=5,
      eval_strategy="epoch",
      save_strategy="epoch",
      logging_strategy="epoch",
      output_dir=output_dir,
      report_to="none",
      learning_rate=2e-5,
      warmup_ratio=0.1,
      lr_scheduler_type="linear",
      load_best_model_at_end=True,
      metric_for_best_model="custom_f1",
   )

   trainer = Trainer(
      model=model,
      args=args,
      train_dataset=train_dataset,
      eval_dataset=val_dataset,
      compute_metrics=compute_metrics,
      tokenizer=tokenizer,
   )

   trainer.train()

   trainer.save_model(output_dir)  # ✅ Save model manually
   tokenizer.save_pretrained(output_dir)  # ✅ Save tokenizer too


# %%
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import pandas as pd
import re
from tqdm import tqdm

NUM_FOLDS = 5
model_ckpts = [f"output_fold_{i+1}" for i in range(NUM_FOLDS)]

# Load all models and tokenizers
models = [AutoModelForSequenceClassification.from_pretrained(ckpt).to("cuda").eval() for ckpt in model_ckpts]
tokenizer = AutoTokenizer.from_pretrained(model_ckpts[0])  # same tokenizer for all

documents = load_documents(base_path, "train")
predictions = []
row_id = 0

test_article_ids, test_contexts, test_citations, test_encoded_labels, test_logits = [], [], [], [], []

for article_id, text in tqdm(documents.items()):
   citations = extract_data_citations(text)
   for citation in citations:
      context = get_context(text, citation)
      encoding = tokenizer(
         context,
         citation,
         truncation=True,
         padding="max_length",
         max_length=512,
         return_tensors="pt"
      ).to("cuda")

      test_article_ids.append(article_id)
      test_contexts.append(context)
      test_citations.append(citation)

      # Accumulate logits from all models
      all_logits = []
      with torch.no_grad():
         for model in models:
            output = model(**encoding)
            all_logits.append(output.logits)

      avg_logits = torch.stack(all_logits).mean(dim=0)  # (1, 3)
      pred = avg_logits.argmax(dim=1).item()
      test_encoded_labels.append(pred)
      test_logits.append
      label = label_encoder.inverse_transform([pred])[0]

      if label != "Not_A_Citation":
         doi_match = re.search(r"(10\.\d{4,9}/[^\s\"']+)", citation)
         if doi_match:
            citation = f"https://doi.org/{doi_match.group(0)}"
         else:
            citation = citation.strip().rstrip(".,;)")
         predictions.append({
            "row_id": row_id,
            "article_id": article_id,
            "dataset_id": citation,
            "type": label
         })
         row_id += 1

preds = pd.DataFrame(predictions)

if any(preds.duplicated(subset=["article_id", "dataset_id"])):
   raise Exception("Found duplicated rows.")

for label in ["Primary", "Secondary", "Not_A_Citation"]:
   preds_label = preds[preds["type"] == label]
   print(f"\n=== Type: {label} ===")
   print(f"Number of predictions: {len(preds_label)}")
   display(preds_label.head())

preds.to_csv("submission.csv", index=False)
print("Saved predictions to submission.csv ✨")
display(preds.head())


# %%
# import os
# predictions_set = set()
# true_labels_set = set()
# for i in predictions:
#    predictions_set.add((i["article_id"], i["dataset_id"], i["type"]))
# for i in labels_df.itertuples():
#    if os.path.exists(base_path + 'train/PDF/' + i.article_id + '.pdf'):
#       if i.type == "Missing":
#          continue
#       true_labels_set.add((i.article_id, i.dataset_id, i.type))


# %%
# len(true_labels_set)


# %%
# def compute_f1_score(true_set, pred_set):

#    tp = len(true_set & pred_set)
#    fp = len(pred_set - true_set)
#    fn = len(true_set - pred_set)

#    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
#    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
#    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

#    return {
#       "precision": precision,
#       "recall": recall,
#       "f1": f1,
#       "tp": tp,
#       "fp": fp,
#       "fn": fn,
#    }
   

# f1_score = compute_f1_score(true_labels_set, predictions_set)
# print(f1_score)
