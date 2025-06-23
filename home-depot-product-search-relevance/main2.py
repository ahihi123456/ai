# %% [markdown]
#  # Home Depot Search Relevance - BERT Regression Pipeline

# %%
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import (
   BertTokenizerFast,
   BertModel,
   BertConfig,
   BertPreTrainedModel,
   Trainer,
   TrainingArguments,
   AutoModelForSequenceClassification,
   AutoTokenizer,
   DataCollatorWithPadding,
   set_seed
)
import torch
import torch.nn as nn
from torch.utils.data import Dataset as TorchDataset


# %%
# Set seed for reproducibility
set_seed(42)


# %% [markdown]
#  ## Load Data

# %%
train_df = pd.read_csv("train.csv", encoding="ISO-8859-1")
test_df = pd.read_csv("test.csv", encoding="ISO-8859-1")
product_descriptions = pd.read_csv("product_descriptions.csv", encoding="ISO-8859-1")
attributes = pd.read_csv("attributes.csv", encoding="ISO-8859-1")


# %%
# Preprocessing: join product descriptions
train_df = train_df.merge(product_descriptions, on="product_uid", how="left")
test_df = test_df.merge(product_descriptions, on="product_uid", how="left")

# Join brand as additional signal
attr_brand = attributes[attributes["name"].str.lower() == "brand name"]
attr_brand = attr_brand[["product_uid", "value"]].rename(columns={"value": "brand"})
train_df = train_df.merge(attr_brand, on="product_uid", how="left")
test_df = test_df.merge(attr_brand, on="product_uid", how="left")

# Fill NAs
train_df = train_df.fillna("none")
test_df = test_df.fillna("none")


# %% [markdown]
#  ## Tokenization & Dataset Preparation

# %%
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")


# %%
from sklearn.model_selection import train_test_split

def combine_text(row):
   return f"Search: {row['search_term']} [SEP] Title: {row['product_title']} [SEP] Brand: {row['brand']} [SEP] Desc: {row['product_description']}"

# train_texts = train_df.apply(combine_text, axis=1)
test_texts = test_df.apply(combine_text, axis=1)

train_texts_all = train_df.apply(combine_text, axis=1)
train_labels_all = train_df["relevance"].values

train_texts, val_texts, train_labels, val_labels = train_test_split(
   train_texts_all,
   train_labels_all,
   test_size=0.1,
   random_state=42
)


# %%
train_encodings = tokenizer(list(train_texts), truncation=True, padding=True, max_length=128)
val_encodings = tokenizer(list(val_texts), truncation=True, padding=True, max_length=128)
test_encodings = tokenizer(list(test_texts), truncation=True, padding=True, max_length=128)


# %% [markdown]
#  ## Torch Dataset

# %%
class RelevanceDataset(TorchDataset):
   def __init__(self, encodings, labels=None):
      self.encodings = encodings
      self.labels = labels

   def __getitem__(self, idx):
      item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
      if self.labels is not None:
         item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float)
      return item

   def __len__(self):
      return len(self.encodings["input_ids"])


# %%
train_dataset = RelevanceDataset(train_encodings, train_labels)
val_dataset = RelevanceDataset(val_encodings, val_labels)
test_dataset = RelevanceDataset(test_encodings)


# %% [markdown]
#  ## BERT for Regression

# %%
class BertRegressionModel(BertPreTrainedModel):
   def __init__(self, config):
      super().__init__(config)
      self.bert = BertModel(config)
      self.regressor = nn.Linear(config.hidden_size, 1)
      self.init_weights()

   def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, labels=None):
      outputs = self.bert(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
      logits = self.regressor(outputs.pooler_output).squeeze(-1)
      loss = None
      if labels is not None:
         loss = nn.MSELoss()(logits, labels)
      return {"loss": loss, "logits": logits}


# %%
model = BertRegressionModel.from_pretrained("bert-base-uncased")


# %% [markdown]
#  ## Training

# %%
training_args = TrainingArguments(
   output_dir="./results",
   eval_strategy="steps",
   save_strategy="steps",
   logging_strategy="steps",
   logging_steps=500,
   load_best_model_at_end=True,
   metric_for_best_model="rmse",
   greater_is_better=False,
   save_total_limit=1,
   learning_rate=2e-5,
   lr_scheduler_type="linear",
   warmup_ratio=0.1,
   per_device_train_batch_size=32,
   per_device_eval_batch_size=32,
   num_train_epochs=3,
   weight_decay=0.01,
   logging_dir="./logs",
   report_to="none"
)


# %%
def compute_metrics(eval_pred):
   logits, labels = eval_pred
   preds = logits
   rmse = np.sqrt(np.mean((preds - labels) ** 2))
   return {"rmse": rmse}


# %%
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

trainer = Trainer(
   model=model,
   args=training_args,
   train_dataset=train_dataset,
   eval_dataset=val_dataset,
   tokenizer=tokenizer,
   data_collator=data_collator,
   compute_metrics=compute_metrics,
)


# %%
trainer.train()


# %% [markdown]
#  ## Inference & Submission

# %%
test_dataset = RelevanceDataset(test_encodings, [1] * len(test_encodings["input_ids"]))  # Dummy labels for test set


# %%
preds = trainer.predict(test_dataset)
predictions = preds.predictions
predictions = np.clip(predictions, 1.0, 3.0)


# %%
submission = pd.DataFrame({"id": test_df["id"], "relevance": predictions})
submission.to_csv("submission.csv", index=False)
submission.head()
