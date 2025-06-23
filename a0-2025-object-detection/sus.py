import os

# Constants
IMAGE_SIZE = 640
LABEL_DIRS = ["datasets/Train/labels", "datasets/Val/labels"]

def convert_to_yolo_format(xmin, ymin, xmax, ymax, img_w, img_h):
    x_center = (xmin + xmax) / 2.0 / img_w
    y_center = (ymin + ymax) / 2.0 / img_h
    width = (xmax - xmin) / img_w
    height = (ymax - ymin) / img_h
    return x_center, y_center, width, height

for label_dir in LABEL_DIRS:
    for file in os.listdir(label_dir):
        if not file.endswith(".txt"):
            continue
        path = os.path.join(label_dir, file)
        new_lines = []

        with open(path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue  # skip bad lines

                cls, xmin, ymin, xmax, ymax = map(float, parts)
                xc, yc, w, h = convert_to_yolo_format(xmin, ymin, xmax, ymax, IMAGE_SIZE, IMAGE_SIZE)

                # Check for invalid values (outside 0–1 range)
                if not all(0 <= v <= 1 for v in [xc, yc, w, h]):
                    print(f"❌ Out-of-bounds in {file}: {xc:.2f}, {yc:.2f}, {w:.2f}, {h:.2f}")
                    continue

                new_lines.append(f"{int(cls)} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        with open(path, "w") as f:
            f.write("\n".join(new_lines))
