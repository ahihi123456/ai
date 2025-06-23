# %%
# Set seeds for reproducibility
import torch
import numpy as np
import random
import os


random.seed(42)
np.random.seed(42)
os.environ['PYTHONHASHSEED'] = '42'
torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True


# %%
import json
import pandas as pd
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the label mapping
with open("label_num_to_disease_map.json", "r") as f:
   label_map = json.load(f)

# Load training data
train_df = pd.read_csv("train.csv")

from collections import Counter

# Count the frequency of each class label in the training data
class_counts = Counter(train_df['label'])

# Calculate weights as the inverse of class frequencies
num_classes = len(class_counts)
weights = [1.0 / class_counts[label] for label in range(num_classes)]

# Normalize the weights
sum_weights = sum(weights)
weights = [w / sum_weights for w in weights]

# Convert weights to a tensor and move to the correct device
weights = torch.tensor(weights, dtype=torch.float).to(device)



# %%
from sklearn.model_selection import StratifiedKFold

# Initialize the cross-validation splitter
n_splits = 5  # Number of folds
stratified_kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

# Split the data indices
folds = stratified_kfold.split(X=train_df.index, y=train_df['label'])


# %%
from torchvision import transforms

# Data augmentation and normalization for training
train_transform = transforms.Compose(
   [
      transforms.Resize((384, 384)),
      transforms.RandomResizedCrop(384),
      transforms.RandomHorizontalFlip(),
      transforms.RandomRotation(15),
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
   ]
)

# Normalization for validation and test sets
val_transform = transforms.Compose(
   [
      transforms.Resize((384, 384)),
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
   ]
)


# %%
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class CassavaDataset(Dataset):
   def __init__(self, df, root_dir, transform=None):
      self.df = df
      self.root_dir = root_dir
      self.transform = transform

   def __len__(self):
      return len(self.df)

   def __getitem__(self, idx):
      img_name = self.df.iloc[idx]["image_id"]
      if "label" in self.df.columns:
         label = self.df.iloc[idx]["label"]
      else:
         label = -1
      img_path = os.path.join(self.root_dir, img_name)
      image = Image.open(img_path).convert("RGB")  # Open and convert to RGB
      if self.transform:
         image = self.transform(image)
      return image, label


# %%
import torchvision.models as models
import torch.nn as nn
import timm

def initialize_model():
   model = timm.create_model('resnext50_32x4d', pretrained=True, num_classes=len(label_map))
   model = model.to(device)
   return model


# %%
# To store metrics from each fold
all_val_accuracies = []
all_val_losses = []
all_class_reports = []


# %%
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from sklearn.metrics import classification_report

# %%
# Initialize the best model weights and other parameters
num_epochs = 15

for fold_idx, (train_idx, val_idx) in enumerate(folds):
   print(f"\nFold {fold_idx + 1}/{n_splits}")

   # Reset the model and optimizer for each fold
   model = initialize_model()
   criterion = nn.CrossEntropyLoss()
   optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-6)
   scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=5, verbose=True)
   model = model.to(device)

   # Get the training and validation data using the current fold indices
   train_df_fold = train_df.iloc[train_idx]
   val_df_fold = train_df.iloc[val_idx]

   # Create datasets and data loaders for the current fold
   train_dataset = CassavaDataset(df=train_df_fold, root_dir='train_images', transform=train_transform)
   val_dataset = CassavaDataset(df=val_df_fold, root_dir='train_images', transform=val_transform)

   train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
   val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
   best_val_acc = 0

   # Train and validate the model for the current fold
   for epoch in range(num_epochs):
      model.train()
      running_loss = 0.0
      batch_count = 0

      train_loader_tqdm = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} Training", leave=False)
      for images, labels in train_loader_tqdm:
         images = images.to(device)
         labels = labels.to(device)

         optimizer.zero_grad()
         outputs = model(images)
         loss = criterion(outputs, labels)
         loss.backward()
         optimizer.step()

         running_loss += loss.item()
         batch_count += 1

         avg_loss = running_loss / batch_count
         train_loader_tqdm.set_postfix({'Loss': f'{avg_loss:.4f}'})

      train_loader_tqdm.close()

      model.eval()
      val_loss = 0.0
      val_correct = 0
      val_total = 0
      all_predictions = []
      all_labels = []

      val_loader_tqdm = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{num_epochs} Validating", leave=False)
      with torch.no_grad():
         for images_val, labels_val in val_loader_tqdm:
            images_val = images_val.to(device)
            labels_val = labels_val.to(device)

            outputs_val = model(images_val)
            loss_val = criterion(outputs_val, labels_val)
            val_loss += loss_val.item()

            _, predicted = torch.max(outputs_val.data, 1)
            val_total += labels_val.size(0)
            val_correct += (predicted == labels_val).sum().item()

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels_val.cpu().numpy())

            avg_val_loss = val_loss / (val_loader_tqdm.n + 1)
            val_loader_tqdm.set_postfix({'Val Loss': f'{avg_val_loss:.4f}'})

      val_loader_tqdm.close()

      val_accuracy = val_correct / val_total
      epoch_val_loss = val_loss / len(val_loader)

      # Update the learning rate scheduler
      scheduler.step(epoch_val_loss)

      # Check for early stopping
      if val_accuracy > best_val_acc:
         best_val_acc = val_accuracy
         torch.save(model.state_dict(), f"best_model_fold_{fold_idx}.pth")


      print(f"Epoch {epoch + 1}/{num_epochs}, "
            f"Training Loss: {running_loss / len(train_loader):.4f}, "
            f"Validation Loss: {epoch_val_loss:.4f}, "
            f"Validation Accuracy: {val_accuracy:.4f}")

   # After training this fold, evaluate and store results
   model.load_state_dict(torch.load(f"best_model_fold_{fold_idx}.pth"))
   model.eval()

   # Generate predictions for the validation set
   val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
   all_predictions_fold = []
   all_labels_fold = []

   with torch.no_grad():
      for images_val, labels_val in val_loader:
         images_val = images_val.to(device)
         labels_val = labels_val.to(device)

         outputs_val = model(images_val)
         _, predicted = torch.max(outputs_val.data, 1)
         all_predictions_fold.extend(predicted.cpu().numpy())
         all_labels_fold.extend(labels_val.cpu().numpy())

   # Get classification report
   class_report = classification_report(all_labels_fold, all_predictions_fold, digits=4)

   # Store metrics
   all_val_accuracies.append(best_val_acc)
   all_val_losses.append(epoch_val_loss)
   all_class_reports.append(class_report)



# %%
# Calculate average metrics across all folds
avg_val_accuracy = np.mean(all_val_accuracies)
avg_val_loss = np.mean(all_val_losses)

# Print summary
print("\n=== Final Results ===")
print(f"Average Validation Accuracy: {avg_val_accuracy:.4f}")
print(f"Average Validation Loss: {avg_val_loss:.4f}")

# Print classification reports for each fold
for fold_idx, report in enumerate(all_class_reports):
   print(f"\nClassification Report for Fold {fold_idx + 1}:\n{report}")


# %%
NUM_FOLDS = 5
all_fold_logits = []

# Create test dataset and loader
test_images = pd.DataFrame({"image_id": os.listdir("test_images")})
test_dataset = CassavaDataset(
   df=test_images,
   root_dir="test_images",
   transform=val_transform,
)
test_loader = DataLoader(
   test_dataset,
   batch_size=32,
   shuffle=False,
   num_workers=4,
)

# Make predictions for each fold
for fold in range(NUM_FOLDS):
   print(f"Inferencing with fold {fold} model...")
   model = initialize_model()  # Re-init your model here
   model.load_state_dict(torch.load(f"best_model_fold_{fold}.pth"))
   model.eval()
   model.to(device)

   fold_logits = []

   with torch.no_grad():
      for images, _ in test_loader:
         images = images.to(device)
         outputs = model(images)  # (B, num_classes)
         fold_logits.append(outputs.cpu())

   all_fold_logits.append(torch.cat(fold_logits))  # shape: (num_test_samples, num_classes)

# Stack and average logits across folds
avg_logits = torch.stack(all_fold_logits).mean(dim=0)  # shape: (num_test_samples, num_classes)
final_predictions = torch.argmax(avg_logits, dim=1).numpy()

# Create submission DataFrame
submission_df = pd.DataFrame(
   {
      "image_id": test_images["image_id"].astype(str),
      "label": final_predictions,
   }
)
submission_df.to_csv("submission.csv", index=False)



