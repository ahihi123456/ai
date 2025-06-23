# %%
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import cv2
from PIL import Image
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight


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

seed_everything(69420)

# %%
# === Subtask 1 ===
img_path = 'train/129.jpg'
img = Image.open(img_path)
width, height = img.size
total_pixels = width * height


# %%
# === Subtask 2 ===
df = pd.read_csv('train_data.csv')  # should have columns: CodeID, Label
label_counts = df['Label'].value_counts()
least_common = label_counts.min()
most_common = label_counts.max()
ratio = least_common / most_common


# %%
# === Prepare output CSV ===
output = [
   {'subtaskID': 1, 'datapointID': 0, 'answer': float(total_pixels)},
   {'subtaskID': 2, 'datapointID': 0, 'answer': float(ratio)}
]
output = pd.DataFrame(output)
output.to_csv('subtasks_1_2_output.csv', index=False)

# %%
# --- Config ---
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10
SEED = 69420
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# %%
# --- Dataset ---
class ImageDataset(Dataset):
   def __init__(self, filepaths, labels=None, transform=None):
      self.filepaths = filepaths
      self.labels = labels
      self.transform = transform

   def __len__(self):
      return len(self.filepaths)

   def __getitem__(self, idx):
      image = Image.open(self.filepaths[idx]).convert('RGB')
      if self.transform:
         image = self.transform(image)
      if self.labels is not None:
         label = self.labels[idx]
         return image, label
      else:
         return image


# %%
# --- DataFrame ---
df = pd.read_csv('train_data.csv')
df['filepath'] = df['CodeID'].astype(str) + '.jpg'
df['filepath'] = df['filepath'].apply(lambda x: os.path.join('train', x))


# %%
# --- Train/Val Split ---
X_train, X_val, y_train, y_val = train_test_split(df['filepath'], df['Label'], test_size=0.2, stratify=df['Label'], random_state=SEED)


# %%
# --- Transforms ---
train_tf = transforms.Compose([
   transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
   # transforms.RandomHorizontalFlip(),
   # transforms.RandomRotation(15),
   transforms.ToTensor(),
   transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
val_tf = transforms.Compose([
   transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
   transforms.ToTensor(),
   transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


# %%
# --- Datasets & Loaders ---
train_ds = ImageDataset(X_train.tolist(), y_train.tolist(), transform=train_tf)
val_ds = ImageDataset(X_val.tolist(), y_val.tolist(), transform=val_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)


# %%
# --- Model ---
model = models.resnet18(pretrained=True)
model.fc = nn.Sequential(
   nn.Dropout(0.5),
   nn.Linear(model.fc.in_features, 1),
)
model = model.to(DEVICE)

for name, param in model.named_parameters():
   if "layer3" in name or "layer4" in name or "fc" in name:
      param.requires_grad = True
   else:
      param.requires_grad = False


# %%
# --- Loss, Optimizer, Class Weights ---
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
weights = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
criterion = nn.BCEWithLogitsLoss(pos_weight=weights[1])
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)

from torch.optim.lr_scheduler import ReduceLROnPlateau

scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)


# %%
from tqdm import tqdm

# --- Training Loop with Early Stopping and tqdm ---
best_val_loss = float('inf')
patience = 0

for epoch in range(EPOCHS):
   print(f"\nEpoch {epoch+1}/{EPOCHS}")
   model.train()
   train_loss = 0
   train_bar = tqdm(train_loader, desc="Training", leave=False)
   train_correct = 0

   for images, labels in train_bar:
      images = images.to(DEVICE)
      labels = labels.float().unsqueeze(1).to(DEVICE)

      optimizer.zero_grad()
      outputs = model(images)
      loss = criterion(outputs, labels)
      loss.backward()
      optimizer.step()

      train_loss += loss.item()
      train_bar.set_postfix(loss=loss.item())
      train_correct += ((outputs > 0.5).float() == labels).sum().item()

   train_loss /= len(train_loader)

   # --- Validation ---
   model.eval()
   val_loss = 0
   val_bar = tqdm(val_loader, desc="Validation", leave=False)
   val_correct = 0

   with torch.no_grad():
      for images, labels in val_bar:
         images = images.to(DEVICE)
         labels = labels.float().unsqueeze(1).to(DEVICE)
         outputs = model(images)
         loss = criterion(outputs, labels)
         val_loss += loss.item()
         val_bar.set_postfix(loss=loss.item())
         val_correct += ((outputs > 0.5).float() == labels).sum().item()

   val_loss /= len(val_loader)

   print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Train Acc: {train_correct / len(train_ds):.4f} | Val Acc: {val_correct / len(val_ds):.4f}")

   # --- Early Stopping ---
   if val_loss < best_val_loss:
      best_val_loss = val_loss
      torch.save(model.state_dict(), 'best_model.pth')
      patience = 0
   else:
      patience += 1
      if patience >= EARLY_STOPPING_PATIENCE:
         print("Early stopping triggered.")
         break


# %%
# --- Load best model ---
model.load_state_dict(torch.load('best_model.pth'))
model.eval()


# %%
# --- Predict on test set ---
test_dir = 'test'
test_files = sorted([f for f in os.listdir(test_dir) if f.endswith('.jpg')], key=lambda x: int(os.path.splitext(x)[0]))
test_paths = [os.path.join(test_dir, fname) for fname in test_files]

test_ds = ImageDataset(test_paths, transform=val_tf)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

all_preds = []
with torch.no_grad():
   for images in test_loader:
      images = images.to(DEVICE)
      outputs = model(images)
      probs = torch.sigmoid(outputs)
      preds = (probs > 0.5).int().cpu().numpy()
      all_preds.extend(preds.flatten())


# %%
# --- Format subtask 3 output ---
subtask3 = pd.DataFrame({
   'subtaskID': 3,
   'datapointID': [int(os.path.splitext(f)[0]) for f in test_files],
   'answer': all_preds
})


# %%
# --- Load subtask 1 & 2 and merge ---
subtask1_2 = pd.read_csv('subtasks_1_2_output.csv')
final = pd.concat([subtask1_2, subtask3], ignore_index=True)
final.to_csv('final_submission.csv', index=False)


# %%
for name, param in model.named_parameters():
   if param.requires_grad:
      print(name)


