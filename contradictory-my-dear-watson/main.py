# %%
# Natural Language Inference (Multilingual) using Hugging Face Trainer and XLM-Roberta

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import numpy as np
import random
import os

# %%
def set_seed(seed):
   random.seed(seed)
   np.random.seed(seed)
   os.environ['PYTHONHASHSEED'] = str(seed)
   torch.manual_seed(seed)
   torch.cuda.manual_seed(seed)
   torch.cuda.manual_seed_all(seed)
   torch.backends.cudnn.deterministic = True
   torch.backends.cudnn.benchmark = False

set_seed(42)

# %%
# Load data
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# Split train/validation
train_split, val_split = train_test_split(train_df, test_size=0.2, stratify=train_df[['label', 'language']], random_state=42)


# %%
# Model and tokenizer
MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Tokenization function
def tokenize_function(example):
   return tokenizer(example["premise"], example["hypothesis"], truncation=True, padding="max_length", max_length=128)


# %%
# Convert to Hugging Face Dataset
train_dataset = Dataset.from_pandas(train_split)
val_dataset = Dataset.from_pandas(val_split)
test_dataset = Dataset.from_pandas(test_df)

train_dataset = train_dataset.map(tokenize_function, batched=True)
val_dataset = val_dataset.map(tokenize_function, batched=True)
test_dataset = test_dataset.map(tokenize_function, batched=True)

train_dataset = train_dataset.rename_column("label", "labels")
train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset = val_dataset.rename_column("label", "labels")
val_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
test_dataset.set_format("torch", columns=["input_ids", "attention_mask"])


# %%
# Load model
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

# Training arguments
training_args = TrainingArguments(
   output_dir="./results2",
   eval_strategy="steps",
   save_strategy="steps",
   learning_rate=1e-5,
   per_device_train_batch_size=16,
   per_device_eval_batch_size=16,
   num_train_epochs=5,
   weight_decay=0.01,
   logging_dir="./logs",
   logging_strategy='steps',
   logging_steps=50,
   eval_steps=50,
   save_steps=50,
   report_to='none',
   load_best_model_at_end=True,
   metric_for_best_model="overall_accuracy",
   save_total_limit=1,
   warmup_steps=500,
   lr_scheduler_type="linear",
)

from collections import defaultdict
import numpy as np

# Store the languages for each example during eval
lang_list = val_dataset["language"]  # This assumes 'language' is in val_dataset

def compute_metrics(eval_pred):
   logits, labels = eval_pred
   predictions = torch.argmax(torch.tensor(logits), dim=1).numpy()
   labels = np.array(labels)

   overall_accuracy = (predictions == labels).mean()
   metrics = {"overall_accuracy": overall_accuracy}

   # Compute accuracy per language
   per_lang = defaultdict(lambda: {"correct": 0, "total": 0})
   for pred, label, lang in zip(predictions, labels, lang_list):
      per_lang[lang]["correct"] += int(pred == label)
      per_lang[lang]["total"] += 1

   for lang, vals in per_lang.items():
      acc = vals["correct"] / vals["total"]
      metrics[f"accuracy_{lang.lower()}"] = acc

   return metrics

# Trainer
trainer = Trainer(
   model=model,
   args=training_args,
   train_dataset=train_dataset,
   eval_dataset=val_dataset,
   tokenizer=tokenizer,
   compute_metrics=compute_metrics
)

# Train
trainer.train()


# %%
# Predict on test set
preds = trainer.predict(test_dataset)
labels = torch.argmax(torch.tensor(preds.predictions), dim=1).numpy()

# Create submission file
submission = pd.DataFrame({"id": test_df["id"], "prediction": labels})
submission.to_csv("submission.csv", index=False)
print("submission.csv saved")



