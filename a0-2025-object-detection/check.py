import cv2
from pathlib import Path

for split in ["Train", "Val"]:
   img_dir = Path(f"datasets/{split}/images")
   if not img_dir.exists():
      continue

   for img_file in img_dir.glob("*.*"):
      img = cv2.imread(str(img_file))
      if img is None:
         print(f"❌ Bad image: {img_file}")
