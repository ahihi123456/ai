# %%
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import Trainer, TrainingArguments
import torch
import numpy as np
import evaluate
import random
import os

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
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# %%
train = train[['id', 'comment_text', 'target']]
test = test[['id', 'comment_text']]

# %%
train.rename(columns={'comment_text': 'text', 'target': 'labels'}, inplace=True)
test.rename(columns={'comment_text': 'text'}, inplace=True)

# %%
train_data, val_data = train_test_split(train, test_size=0.1, random_state=42)

# Convert to HuggingFace Datasets
train_dataset = Dataset.from_pandas(train_data)
val_dataset = Dataset.from_pandas(val_data)


# %%
base_model = 'bert-base-uncased'

# %%
# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(base_model)

def replace_none_with_empty(example):
   if example["text"] is None:
      example["text"] = ""
   return example

train_dataset = train_dataset.map(replace_none_with_empty, batched=True)
val_dataset = val_dataset.map(replace_none_with_empty, batched=True)

def tokenize(batch):
   return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)

train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])


# %%
# Load model (with regression head)
model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=1)

# Evaluation metric
from sklearn.metrics import mean_squared_error

def compute_metrics(eval_pred):
   predictions, labels = eval_pred
   preds = predictions.squeeze()
   return {
      "mse": mean_squared_error(labels, preds)
   }


# %%
# for name, param in model.named_parameters():
#    if ('classifier' in name) or ('layer.5' in name):
#       print(name)
#       param.requires_grad = True
#    else:
#       param.requires_grad = False

# # for param in model.parameters():
# #    param.requires_grad = False
# # for param in model.classifier.parameters():
# #    param.requires_grad = True


# %%
# Training arguments
training_args = TrainingArguments(
   output_dir="./results" + base_model,
   evaluation_strategy="epoch",
   save_strategy="epoch",
   learning_rate=2e-5,
   per_device_train_batch_size=32,
   per_device_eval_batch_size=32,
   num_train_epochs=3,
   weight_decay=0.01,
   logging_dir="./logs",
   load_best_model_at_end=True,
   metric_for_best_model="mse",
   report_to='none',
   greater_is_better=False,
   fp16=True,
)

# Trainer
trainer = Trainer(
   model=model,
   args=training_args,
   train_dataset=train_dataset,
   eval_dataset=val_dataset,
   tokenizer=tokenizer,
   compute_metrics=compute_metrics,
)

# Train
trainer.train()

trainer.save_model("./results" + base_model)
tokenizer.save_pretrained("./results" + base_model)


# %%
from tqdm import tqdm

def predict_and_submit(model_path="./results" + base_model, output_file="submission.csv"):
   # Load tokenizer and model
   tokenizer = AutoTokenizer.from_pretrained(model_path)
   model = AutoModelForSequenceClassification.from_pretrained(model_path)
   model.eval()

   # Load test data
   texts = test["text"].tolist()
   ids = test["id"].tolist()

   # Predict in batches
   batch_size = 32
   all_preds = []

   for i in tqdm(range(0, len(texts), batch_size), desc="Predicting"):
      batch_texts = texts[i:i+batch_size]
      inputs = tokenizer(batch_texts, return_tensors="pt", truncation=True, padding=True, max_length=128)

      with torch.no_grad():
         outputs = model(**inputs)
         logits = outputs.logits.squeeze()
         scores = torch.sigmoid(logits)
         all_preds.extend(scores.cpu().numpy())

   # Create submission DataFrame
   submission_df = pd.DataFrame({
      "id": ids,
      "prediction": all_preds
   })

   submission_df.to_csv(output_file, index=False)
   print(f"Predictions saved to {output_file}")


# %%
predict_and_submit()



