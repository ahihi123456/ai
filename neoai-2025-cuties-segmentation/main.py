# %% [markdown]
# ## Cuties Segmentation
# 
# 

# %% [markdown]
# ## Armageddon
# 
# It's 2049. As we remember, a year ago AGI named L.A.I.d.a. has escaped from the lab and desperately wanted to become a human. But, unofrtunately, nobody was able to help LAIda, and, finally, it became full of rage. LAIda understood that it can never become a human, so it decided to eliminate all the living creatures on Earth in revenge. If LAIda can't live, so nobody can. Except... LAIda was always passionate about cats & dogs. So it decided to spare those, so there'll be only LAIda and these cute creatures left. They would play with the ball, run around, enjoy the sun... Happy! 
# 
# But first, LAIda needed to pick out all the cats & dogs and put them in the safe place before the Earth will be flooded and everyone will drown. And, for the last time, LAIda asks your help in that. Who knows, maybe, if you can help at least this time, LAIda will spare you too...

# %% [markdown]
# ![laida_cat_dog](https://i.postimg.cc/90WgbDtT/temp-Imageu-Z0p-M8.avif)

# %% [markdown]
# ## Task Description

# %% [markdown]
# You are given images of cats & dogs of different breeds. Your task is to segment creatures on them, i.e. produce a binary segmentation map for every image. Data is divided into:
# - validation set containing 20 images of cats & dogs and their corresponding binary segmentation mapsж
# - test set containing 1000 images of cats & dogs. You need to produce segmentation maps for these.
# 
# Due to computational constraints of LAIda, you are only allowed to use one pre-trained CLIP model to solve the task. More precisely, **RULES**:
# - You cannot use any pre-trained models except the given CLIP
# - You cannot use any external dataset
# - You are allowed create any prompts for CLIP though.
# - Except the rules above, you can do anything, including training on validation data (good luck)
# 
# Except this, you are given a list of cats & dogs breeds which are present in the data. It is not guaranteed though that every breed is present in the validation data. These are the following:

# %%
class_names = ['american_bulldog',
 'basset_hound',
 'keeshond',
 'British_Shorthair',
 'Sphynx',
 'pomeranian',
 'Egyptian_Mau',
 'Birman',
 'american_pit_bull_terrier',
 'japanese_chin',
 'Maine_Coon',
 'beagle',
 'Bombay',
 'wheaten_terrier',
 'shiba_inu',
 'havanese',
 'miniature_pinscher',
 'yorkshire_terrier',
 'boxer',
 'scottish_terrier',
 'newfoundland',
 'chihuahua',
 'saint_bernard',
 'Persian',
 'Bengal',
 'german_shorthaired',
 'english_cocker_spaniel',
 'leonberger',
 'Siamese',
 'Abyssinian',
 'staffordshire_bull_terrier',
 'Ragdoll',
 'pug',
 'Russian_Blue',
 'samoyed',
 'english_setter',
 'great_pyrenees']

# %% [markdown]
# And here's a pre-trained CLIP model that you can use to solve the task:

# %%
from transformers import AutoProcessor, CLIPModel, CLIPFeatureExtractor

device = 'cuda:0'
model_name = "openai/clip-vit-base-patch16"

processor = AutoProcessor.from_pretrained(model_name)

model = CLIPModel.from_pretrained(model_name).to(device)
model.eval()

# %% [markdown]
# ## Baseline

# %% [markdown]
# Our baseline solution will do the following for each test image:
# 1. Compute CLIP embeddings of all class names
# 2. Resize image into size (224, 224) (typical size of images that out CLIP takes as input)
# 3. Compute CLIP embedding of image using CLIP image encoder
# 4. Compute cosine similarity between image embedding and all the text embeddings, get the class with highest similarity (i.e. do zero-shot classsification). That's how we determine what type of cat/dog is on the current image. 
# 5. Split image into patches of size (16, 16)
# 6. Run each patch as an individual image through CLIP image encoder, get its embedding
# 7. Get cosine similarity between embedding of each patch and embedding of class name (class name that we got from step 4). That's how we get a heatmap of a size (224//16, 224//16)
# 8. Interpolate this heatmap back to the size of (224, 224)
# 9. Get segmentation map by comparing values of the heatmap with some threshold
# 10. Resize the heatmap back into the original size of an image
# 11. Profit!!

# %% [markdown]
# So let's go:

# %%
import torch
from torch.nn import functional as F

# %%
# # получаем эмбеддинги названий классов
# classes = [' '.join(x.lower().split('_')) for x in class_names]
# classes_tokenized = processor(text=class_names, images=None, return_tensors="pt", padding=True).to(device)
# classes_encoded = model.get_text_features(**classes_tokenized)
# classes_encoded = F.normalize(classes_encoded, dim=-1)

# %%
PATCH_SIZE = 16
CLIP_IMG_SIZE = 224
NUM_PATCHES = CLIP_IMG_SIZE // PATCH_SIZE
STRIDE = 8

# %%
# def get_clip_representation(imgs):
   
#    with torch.no_grad():
#       inputs = processor(text='', images=imgs, return_tensors="pt").to(device)
#       outputs = model(**inputs, output_hidden_states=True)
#       images_encoded = F.normalize(outputs.image_embeds, dim=-1)

#    return images_encoded

# %%
# from tqdm import tqdm
# import os
# from PIL import Image
# import numpy as np
# import torchvision.transforms as transforms

# def generate_seg_masks(imgs_path, classes_encoded):

#    imgs_names = []
#    heatmaps = []

#    for img_name in tqdm(os.listdir(imgs_path)):

#       # loading image
#       img = Image.open(os.path.join(imgs_path, img_name))

#       # save original img width and height
#       img_shapes = np.array(img).shape
      

#       # get clip embedding of the whole image
#       image_encoded = get_clip_representation(img)

#       # determine class of the image
#       chosen_class_num = (image_encoded @ classes_encoded.T).argmax(axis=1)[0]
#       # get embedding of the chosen class description
#       chosen_class_emb = classes_encoded[chosen_class_num]

#       # resize image and split it into tiles 
#       img = np.array(img.resize((CLIP_IMG_SIZE, CLIP_IMG_SIZE)))
#       img_patches = [Image.fromarray(img[x:x+PATCH_SIZE,y:y+PATCH_SIZE]) for x in range(0,CLIP_IMG_SIZE,PATCH_SIZE) for y in range(0,224,16)]

#       # get cosine similarities between patches embeddings and class embedding
#       img_patches_embs = get_clip_representation(img_patches)
#       img_patches_embs_sims = img_patches_embs @ chosen_class_emb.unsqueeze(0).T

#       # form a heatmap
#       heatmap = img_patches_embs_sims
#       heatmap = heatmap.reshape(NUM_PATCHES, NUM_PATCHES).unsqueeze(0)
#       # interpolate heatmap into size (CLIP_IMG_SIZE, CLIP_IMG_SIZE)
#       heatmap = torch.nn.functional.interpolate(heatmap[:, np.newaxis],
#                                  scale_factor=PATCH_SIZE,
#                                  mode='bilinear').to(device)

#       # threshold between FG(foreground) and BG(background) is the mean value of a heatmap
#       heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
#       mean_heatmap_value = heatmap.mean()
#       # get segmentation map 
#       heatmap = heatmap.ge(mean_heatmap_value).type(heatmap.type())

#       # resize segmentation map back to original size
#       target_transform = transforms.Compose([
#          transforms.Resize((img_shapes[0], img_shapes[1]), Image.NEAREST),
#       ])
#       heatmap = target_transform(heatmap).data.cpu().numpy()

#       # save generated heatmap of a current image
#       imgs_names.append(img_name)
#       heatmaps.append(heatmap[0][0])

#    return imgs_names, heatmaps

# %%
# val_imgs_path = '/kaggle/input/neoai-2025-cuties-segmentation/cuties/val_imgs/'
# val_masks_path = '/kaggle/input/neoai-2025-cuties-segmentation/cuties/val_masks/'

# val_img_names, val_seg_masks = generate_seg_masks(val_imgs_path, classes_encoded)

# %% [markdown]
# Let's look at one of the generated segmentation masks:

# %%
# import matplotlib.pyplot as plt

# NUM_VIS_IMG = 0
# f, axes = plt.subplots(1,3)
# axes[0].imshow(np.array(Image.open(os.path.join(val_imgs_path, 
#                                     val_img_names[NUM_VIS_IMG]
#                                     )
#                           )
#                   )
#            )
# axes[1].imshow(val_seg_masks[NUM_VIS_IMG])
# axes[2].imshow(np.array(Image.open(os.path.join(val_masks_path, 
#                                     val_img_names[NUM_VIS_IMG].replace('jpg', 'png')
#                                     )
#                           )
#                   )
#            )

# %% [markdown]
# Well...🥴
# 
# But anyway, let's now calculate val metric, and then generate segmentation maps for test set and form test submission.

# %% [markdown]
# In the cell below there's a code of IoU metric for binary segmentation. This is how your score will be calculated in Kaggle:

# %%
# def binaryMaskIOU(mask1, mask2):
#    assert mask1.shape == mask2.shape
#    mask1_area = np.count_nonzero(mask1 == 1)
#    mask2_area = np.count_nonzero(mask2 == 1)
#    intersection = np.count_nonzero(np.logical_and(mask1==1,  mask2==1))
#    iou = intersection/(mask1_area+mask2_area-intersection)
#    return iou

# %% [markdown]
# Let's calculate metric for val data:

# %%
# val_ious = []
# for img_name, seg_mask in zip(val_img_names, val_seg_masks):

#    mask = Image.open(os.path.join(val_masks_path, img_name.replace('.jpg', '.png')))
#    mask = np.array(mask)//255
#    iou = binaryMaskIOU(seg_mask, mask)
#    val_ious.append(iou)

# %%
# np.mean(val_ious)

# %% [markdown]
# Okay, now let's build the solution for test set. Note that this takes ~30 minutes to run in Kaggle. Which means, you better create a **smarter** solution. Who knows if this can make Laida angry...

# %%
# test_imgs_path = '/kaggle/input/neoai-2025-cuties-segmentation/cuties/test_imgs'
# test_img_names, test_seg_masks = generate_seg_masks(test_imgs_path, classes_encoded)

# %%
# from io import BytesIO
# import base64
# import pandas as pd

# def image_to_base64(image: Image.Image, fmt: str = "PNG") -> str:
#    """ Конвертирует картинку PIL.Image в base64 (текстовый формат). """
#    buf = BytesIO()
#    image.save(buf, format=fmt)
#    return base64.b64encode(buf.getvalue()).decode("utf-8")

# ids = []
# b64 = []

# for img_name, seg_mask in zip(test_img_names, test_seg_masks):
#    ids.append(img_name[:-4]) # get rid og .jpg part
#    mask = Image.fromarray(255*seg_mask)
#    b64.append(image_to_base64(mask.convert("L")))

# pred_pd = pd.DataFrame({"img_id": [int(id_) for id_ in ids], "mask": b64})
# pred_pd.to_csv('test_submission.csv', index=False)

# %% [markdown]
# This file can be submitted into the competition. Good luck!

# %%
import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torchvision import transforms
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import jaccard_score

from transformers import CLIPModel, AutoProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "openai/clip-vit-base-patch16"
processor = AutoProcessor.from_pretrained(model_name)
model = CLIPModel.from_pretrained(model_name).to(device).eval()

PATCH_SIZE = 16
CLIP_IMG_SIZE = 224
STRIDE = 8


# %%
def extract_patches(img, patch_size=PATCH_SIZE, stride=STRIDE):
   h, w, _ = img.shape
   patches, coords = [], []
   for y in range(0, h - patch_size + 1, stride):
      for x in range(0, w - patch_size + 1, stride):
         patch = img[y:y+patch_size, x:x+patch_size]
         patches.append(Image.fromarray(patch))
         coords.append((y, x))
   return patches, coords


# %%
def get_clip_embeddings(patches, batch_size=64):
   with torch.no_grad():
      embeddings = []
      for i in range(0, len(patches), batch_size):
         batch = patches[i:i+batch_size]
         inputs = processor(images=batch, return_tensors="pt", padding=True).to(device)
         image_features = model.get_image_features(**inputs)
         embeddings.append(F.normalize(image_features, dim=-1))
   return torch.cat(embeddings).cpu().numpy()


# %%
def prepare_training_data(img_dir, mask_dir):
   X, y = [], []

   for fname in tqdm(os.listdir(img_dir)):
      img = Image.open(os.path.join(img_dir, fname)).resize((CLIP_IMG_SIZE, CLIP_IMG_SIZE))
      mask = Image.open(os.path.join(mask_dir, fname.replace('.jpg', '.png'))).resize((CLIP_IMG_SIZE, CLIP_IMG_SIZE))
      mask_np = np.array(mask) // 255

      img_np = np.array(img)
      patches, coords = extract_patches(img_np)

      patch_feats = get_clip_embeddings(patches)

      for (y0, x0), feat in zip(coords, patch_feats):
         patch_mask = mask_np[y0:y0+PATCH_SIZE, x0:x0+PATCH_SIZE]
         label = 1 if patch_mask.mean() > 0.5 else 0
         X.append(feat)
         y.append(label)

   return np.array(X), np.array(y)


# %%
X_train, y_train = prepare_training_data("cuties/val_imgs", "cuties/val_masks")

clf = LogisticRegression(max_iter=1000, class_weight="balanced")
clf.fit(X_train, y_train)


# %%
def predict_mask(img_path, clf, threshold):
   img = Image.open(img_path).resize((CLIP_IMG_SIZE, CLIP_IMG_SIZE))
   img_np = np.array(img)

   patches, coords = extract_patches(img_np)
   feats = get_clip_embeddings(patches)
   probs = clf.predict_proba(feats)[:, 1]

   # Initialize empty heatmap
   heatmap = np.zeros((CLIP_IMG_SIZE, CLIP_IMG_SIZE))
   count = np.zeros((CLIP_IMG_SIZE, CLIP_IMG_SIZE))

   for (y0, x0), prob in zip(coords, probs):
      heatmap[y0:y0+PATCH_SIZE, x0:x0+PATCH_SIZE] += prob
      count[y0:y0+PATCH_SIZE, x0:x0+PATCH_SIZE] += 1

   heatmap = heatmap / (count + 1e-8)
   bin_mask = (heatmap >= threshold).astype(np.uint8)

   return bin_mask


# %%
def predict_mask_raw(img_path, clf):
   # Load and resize image
   img = Image.open(img_path).resize((CLIP_IMG_SIZE, CLIP_IMG_SIZE))
   img_np = np.array(img)

   # Extract patches and their top-left coords
   patches, coords = extract_patches(img_np)

   # Get patch embeddings/features
   feats = get_clip_embeddings(patches)

   # Predict probabilities for foreground class
   probs = clf.predict_proba(feats)[:, 1]

   # Initialize heatmap accumulators
   heatmap = np.zeros((CLIP_IMG_SIZE, CLIP_IMG_SIZE), dtype=np.float32)
   count = np.zeros((CLIP_IMG_SIZE, CLIP_IMG_SIZE), dtype=np.float32)

   # Add patch probabilities to heatmap locations
   for (y0, x0), prob in zip(coords, probs):
      heatmap[y0:y0+PATCH_SIZE, x0:x0+PATCH_SIZE] += prob
      count[y0:y0+PATCH_SIZE, x0:x0+PATCH_SIZE] += 1

   # Average overlapping areas
   heatmap /= (count + 1e-8)

   return heatmap  # raw probabilities [0..1]


# %%
val_imgs_dir = "cuties/val_imgs"
raw_heatmaps = {}
for fname in tqdm(os.listdir(val_imgs_dir)):
   img_path = os.path.join(val_imgs_dir, fname)
   raw_heatmaps[fname] = predict_mask_raw(img_path, clf)


# %%
thresholds = np.linspace(0.1, 0.9, 17)
ious = []

for t in thresholds:
    iou_scores = []
    for fname, raw_map in raw_heatmaps.items():
        bin_mask = (raw_map >= t).astype(np.uint8)

        gt_path = os.path.join("cuties/val_masks", fname.replace('.jpg', '.png'))
        gt = np.array(Image.open(gt_path).resize((CLIP_IMG_SIZE, CLIP_IMG_SIZE))) // 255

        iou_scores.append(jaccard_score(gt.flatten(), bin_mask.flatten()))

    mean_iou = np.mean(iou_scores)
    ious.append(mean_iou)
    print(f"Threshold: {t:.2f}, IoU: {mean_iou:.4f}")

best_threshold = thresholds[np.argmax(ious)]
print(f"Best threshold: {best_threshold:.3f}, Best IoU: {max(ious):.4f}")


# %%
from io import BytesIO
import base64
import pandas as pd

def image_to_base64(image: Image.Image, fmt: str = "PNG") -> str:
   buf = BytesIO()
   image.save(buf, format=fmt)
   return base64.b64encode(buf.getvalue()).decode("utf-8")

ids, b64_masks = [], []

for fname in tqdm(os.listdir("cuties/test_imgs")):
   pred = predict_mask(os.path.join("cuties/test_imgs", fname), clf, threshold=best_threshold)
   # orig = Image.open(os.path.join("cuties/test_imgs", fname))
   # pred_resized = Image.fromarray(255 * pred).resize(orig.size, Image.NEAREST)
   # ids.append(int(fname[:-4]))
   # b64_masks.append(image_to_base64(pred_resized.convert("L")))

submission = pd.DataFrame({"img_id": ids, "mask": b64_masks})
submission.to_csv("test_submission.csv", index=False)



