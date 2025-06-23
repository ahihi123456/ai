# %% [markdown]
#  # Multi-Label Toxicity Classification with BERT
# 
#  Using Hugging Face Transformers with Trainer API

# %%
# Import libraries
import pandas as pd
import numpy as np
from transformers import (
   AutoTokenizer,
   AutoModelForSequenceClassification,
   Trainer,
   TrainingArguments,
   EarlyStoppingCallback
)
from sklearn.model_selection import train_test_split
from datasets import Dataset
import torch
from torch import nn
from sklearn.metrics import roc_auc_score


# %%
# Load data
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print(f"Training samples: {len(train)}")
print(f"Test samples: {len(test)}")


# %%
# Preprocessing setup
labels = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
texts = train['comment_text'].values
y = train[labels].values

# Split into train and validation sets
X_train, X_val, y_train, y_val = train_test_split(texts, y, test_size=0.2, random_state=42)

print(f"Train samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")


# %%
# def safe_reduce_dataset(X, y, sample_size=0.2, random_state=42):
#    """Handle cases where stratification isn't possible"""
#    try:
#       # First try with stratification
#       _, X_small, _, y_small = train_test_split(
#          X, y,
#          test_size=sample_size,
#          stratify=y,
#          random_state=random_state
#       )
#    except ValueError:
#       # Fallback to non-stratified split if error occurs
#       _, X_small, _, y_small = train_test_split(
#          X, y,
#          test_size=sample_size,
#          random_state=random_state
#       )
#    return X_small, y_small

# # Reduce dataset size
# X_train, y_train = safe_reduce_dataset(X_train.copy(), y_train.copy(), sample_size=0.2)
# X_val, y_val = safe_reduce_dataset(X_val.copy(), y_val.copy(), sample_size=0.2)

# print(f"Reduced train samples: {len(X_train)}")
# print(f"Reduced val samples: {len(X_val)}")


# %%
# Initialize tokenizer
tokenizer = AutoTokenizer.from_pretrained('distilroberta-base')

# Example tokenization
sample_text = "This is an example comment showing how tokenization works."
tokenizer(sample_text, padding='max_length', truncation=True, max_length=256)


# %%
# Correct Dataset Preparation
def tokenize_function(examples):
   return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=256)

# Convert labels to float32
train_dataset = Dataset.from_dict({
   'text': X_train, 
   'labels': y_train.astype(np.float32)  # Convert to float32
})
val_dataset = Dataset.from_dict({
   'text': X_val, 
   'labels': y_val.astype(np.float32)    # Convert to float32
})

train_dataset = train_dataset.map(tokenize_function, batched=True)
val_dataset = val_dataset.map(tokenize_function, batched=True)

# Set format with correct types
train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
val_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])


# %%
# Initialize model
model = AutoModelForSequenceClassification.from_pretrained(
   'distilroberta-base',
   num_labels=len(labels),
   problem_type="multi_label_classification"
)


# %%
# Custom metrics function
def compute_metrics(eval_pred):
   logits, labels_ = eval_pred
   probabilities = torch.sigmoid(torch.from_numpy(logits)).numpy()
   
   # Calculate ROC AUC for each label
   auc_scores = {}
   for i, label in enumerate(labels):
      try:
         auc_scores[f'roc_auc_{label}'] = roc_auc_score(labels_[:, i], probabilities[:, i])
      except ValueError:
         auc_scores[f'roc_auc_{label}'] = 0.5  # Handle cases with single class
   
   # Calculate mean ROC AUC
   auc_scores['mean_roc_auc'] = np.mean(list(auc_scores.values()))
   return auc_scores


# %%
# Training arguments
training_args = TrainingArguments(
   output_dir='./results',
   evaluation_strategy='epoch',
   save_strategy='epoch',
   learning_rate=2e-5,
   per_device_train_batch_size=16,
   per_device_eval_batch_size=32,
   num_train_epochs=3,
   weight_decay=0.01,
   load_best_model_at_end=True,
   metric_for_best_model='mean_roc_auc',
   greater_is_better=True,
   logging_dir='./logs',
   logging_steps=100,
   report_to='none',
   save_total_limit=2,
   fp16=True
)


# %%
# Create Trainer
trainer = Trainer(
   model=model,
   args=training_args,
   train_dataset=train_dataset,
   eval_dataset=val_dataset,
   compute_metrics=compute_metrics,
   callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)


# %%
# Train the model
trainer.train()


# %%
trainer.save_model('./results')
tokenizer.save_pretrained('./results')

# %%
# Prepare test dataset
test_dataset = Dataset.from_dict({'text': test['comment_text'].values})
test_dataset = test_dataset.map(tokenize_function, batched=True)
test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])


# %%
# Make predictions
predictions = trainer.predict(test_dataset)
logits = predictions.predictions 
probabilities = torch.sigmoid(torch.from_numpy(logits)).numpy()


# %%
# Create submission file
submission = pd.DataFrame({
   'id': test['id'],
   'toxic': probabilities[:, 0],
   'severe_toxic': probabilities[:, 1],
   'obscene': probabilities[:, 2],
   'threat': probabilities[:, 3],
   'insult': probabilities[:, 4],
   'identity_hate': probabilities[:, 5]
})

submission.to_csv('submission.csv', index=False)

print("Submission file created successfully!")



