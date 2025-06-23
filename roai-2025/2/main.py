# %% [markdown]
#  # Byzantine Neume Classification with CNN, K-Fold, Ensembling, and Visual Debug

# %%
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from glob import glob
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode
import random

# %%
def set_seed(seed=42):
   random.seed(seed)
   np.random.seed(seed)
   os.environ['PYTHONHASHSEED'] = str(seed)
   torch.manual_seed(seed)
   torch.cuda.manual_seed(seed)
   torch.cuda.manual_seed_all(seed)
   torch.backends.cudnn.deterministic = True
   torch.backends.cudnn.benchmark = False
set_seed()

# %% [markdown]
#  ## Data Preparation

# %%
THRESHOLD = 90

# %%
train_df = pd.read_csv("train_data.csv")
train_df["step"] = train_df["Effect"].apply(lambda x: int(x) if x.lstrip("-").isdigit() else 0)

label_encoder = LabelEncoder()
train_df["label"] = label_encoder.fit_transform(train_df["Effect"])
num_classes = train_df["label"].nunique()

label_to_step = {
   i: int(label) if label.lstrip('-').isdigit() else 0
   for i, label in enumerate(label_encoder.classes_)
}


# %%
class NeumeDataset(Dataset):
   def __init__(self, df, transform=None):
      self.df = df.reset_index(drop=True)
      self.transform = transform

   def __len__(self):
      return len(self.df)

   def __getitem__(self, idx):
      row = self.df.loc[idx]
      img = cv2.imread(row["Path"], cv2.IMREAD_GRAYSCALE)
      img = np.where(img < THRESHOLD, 0, 255).astype(np.uint8)
      img = cv2.resize(img, (48, 48))
      if self.transform:
         img = self.transform(img)
      label = row["label"]
      return img, label

transform_train = T.Compose([
   T.ToPILImage(),
   # T.RandomRotation(10, interpolation=InterpolationMode.BILINEAR),
   T.RandomAffine(
      degrees=5,
      translate=(0.05, 0.05),
      scale=(0.9, 1.1)
   ),
   T.ToTensor(),
   T.Normalize([0.5], [0.5])
])


transform_val = T.Compose([
   T.ToPILImage(),
   T.ToTensor(),
   T.Normalize([0.5], [0.5])
])


# %% [markdown]
#  ## Model Definition

# %%
class SimpleCNN(nn.Module):
   def __init__(self, num_classes):
      super().__init__()
      self.model = nn.Sequential(
         nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
         nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
         nn.Flatten(),
         nn.Linear(64 * 12 * 12, 128), nn.ReLU(),
         nn.Linear(128, num_classes)
      )

   def forward(self, x):
      return self.model(x)


# %% [markdown]
#  ## Train with Stratified K-Fold

# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

os.makedirs("models", exist_ok=True)
fold_models = []

for fold, (train_idx, val_idx) in enumerate(skf.split(train_df, train_df["label"])):
   print(f"\n[Fold {fold+1}]")
   train_split = train_df.iloc[train_idx]
   val_split = train_df.iloc[val_idx]

   train_ds = NeumeDataset(train_split, transform=transform_train)
   val_ds = NeumeDataset(val_split, transform=transform_val)

   train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
   val_loader = DataLoader(val_ds, batch_size=64)

   model = SimpleCNN(num_classes).to(device)
   optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
   criterion = nn.CrossEntropyLoss()

   best_acc = 0
   for epoch in range(10):
      model.train()
      for x, y in train_loader:
         x, y = x.to(device), y.to(device)
         optimizer.zero_grad()
         loss = criterion(model(x), y)
         loss.backward()
         optimizer.step()

      # Validation
      model.eval()
      preds, labels = [], []
      with torch.no_grad():
         for x, y in val_loader:
            x = x.to(device)
            out = model(x).argmax(dim=1).cpu().numpy()
            preds.extend(out)
            labels.extend(y.numpy())

      acc = accuracy_score(labels, preds)
      print(f"Epoch {epoch+1}: Val Acc = {acc:.4f}")
      if acc > best_acc:
         best_acc = acc
         torch.save(model.state_dict(), f"models/fold{fold}.pt")


# %% [markdown]
#  ## Segmentation and Visualization (Test Only)

# %%
def segment_neumes(path):
   img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
   img = np.where(img < THRESHOLD, 0, 255).astype(np.uint8)
   _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
   contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
   boxes = sorted([cv2.boundingRect(cnt) for cnt in contours], key=lambda b: b[0])

   segments = []
   for (x, y, w, h) in boxes:
      crop = img[y:y+h, x:x+w]
      
      # Make the crop square with padding
      size = max(w, h)
      padded = np.full((size, size), 255, dtype=np.uint8)  # white background
      x_offset = (size - w) // 2
      y_offset = (size - h) // 2
      padded[y_offset:y_offset + h, x_offset:x_offset + w] = crop

      resized = cv2.resize(padded, (48, 48))
      segments.append(resized)

   return segments, img, boxes


def visualize_test_with_preds(path, steps):
   _, img, boxes = segment_neumes(path)
   img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
   for (x, y, w, h), step in zip(boxes, steps):
      cv2.rectangle(img_color, (x, y), (x+w, y+h), (0, 255, 0), 1)
      cv2.putText(img_color, str(step), (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
   plt.figure(figsize=(12, 4))
   plt.imshow(img_color[..., ::-1])
   plt.title("Test Image with Predicted Accumulated Steps")
   plt.axis("off")
   plt.show()


# %% [markdown]
#  ## Load Fold Models for Ensemble Prediction

# %%
def load_fold_models():
   models = []
   for fold in range(5):
      model = SimpleCNN(num_classes).to(device)
      model.load_state_dict(torch.load(f"models/fold{fold}.pt"))
      model.eval()
      models.append(model)
   return models

fold_models = load_fold_models()

def predict_sequence_ensemble(segments):
   acc = 0
   steps = []
   for seg in segments:
      x = transform_val(seg).unsqueeze(0).to(device)
      logits = sum(m(x) for m in fold_models)
      pred = logits.argmax(dim=1).item()
      step = label_to_step[pred]
      acc += step
      steps.append(acc)
   return steps


# %% [markdown]
#  ## Run Prediction on Test Set and Write Submission

# %%
test_df = pd.read_csv("test_data.csv")
results = []

for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
   path = row["datapointID"]
   segments, _, _ = segment_neumes(path)
   steps = predict_sequence_ensemble(segments)
   results.append({
      "subtaskID": 1,
      "datapointID": path,
      "answer": "|".join(map(str, steps))
   })

submission = pd.DataFrame(results)
submission.to_csv("submission.csv", index=False)
print("Saved to submission.csv")


# %% [markdown]
#  ## Visualize Sample Prediction on Test Image

# %%
sample_path = test_df.iloc[272]["datapointID"]
img = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
img = np.where(img < THRESHOLD, 0, 255).astype(np.uint8)
plt.imshow(img, cmap='gray')

# %%
# THRESHOLD = 90
# def segment_neumes(path):
#    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
#    img = np.where(img < THRESHOLD, 0, 255).astype(np.uint8)
#    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
#    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#    boxes = sorted([cv2.boundingRect(cnt) for cnt in contours], key=lambda b: b[0])

#    segments = []
#    for (x, y, w, h) in boxes:
#       crop = img[y:y+h, x:x+w]
      
#       # Make the crop square with padding
#       size = max(w, h)
#       padded = np.full((size, size), 255, dtype=np.uint8)  # white background
#       x_offset = (size - w) // 2
#       y_offset = (size - h) // 2
#       padded[y_offset:y_offset + h, x_offset:x_offset + w] = crop

#       resized = cv2.resize(padded, (48, 48))
#       segments.append(resized)

#    return segments, img, boxes


# def visualize_test_with_preds(path, steps):
#    _, img, boxes = segment_neumes(path)
#    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
#    for (x, y, w, h), step in zip(boxes, steps):
#       cv2.rectangle(img_color, (x, y), (x+w, y+h), (0, 255, 0), 1)
#       cv2.putText(img_color, str(step), (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
#    plt.figure(figsize=(12, 4))
#    plt.imshow(img_color[..., ::-1])
#    plt.title("Test Image with Predicted Accumulated Steps")
#    plt.axis("off")
#    plt.show()

sample_path = test_df.iloc[15]["datapointID"]
img = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
img = np.where(img < THRESHOLD, 0, 255).astype(np.uint8)
segments, _, _ = segment_neumes(sample_path)
steps = predict_sequence_ensemble(segments)
visualize_test_with_preds(sample_path, steps)
# plt.imshow(segments[0], cmap='gray')

# %%
# Load the CSV
train_df = pd.read_csv("train_data.csv")  # Adjust if file is elsewhere

# Sample N images to visualize
N = 25
sample_df = train_df.sample(N, random_state=42).reset_index(drop=True)

plt.figure(figsize=(15, 15))
for i, row in sample_df.iterrows():
   path = row["Path"]
   label = row["Effect"]
   img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
   img = np.where(img < THRESHOLD, 0, 255).astype(np.uint8)

   plt.subplot(5, 5, i + 1)
   plt.imshow(img, cmap="gray")
   plt.title(str(path) + ' ' + str(label))
   plt.axis("off")

plt.suptitle("Random Train Samples and Their Labels (Steps or Symbols)", fontsize=14)
plt.tight_layout()
plt.show()
