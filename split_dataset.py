import os
import random
import shutil

base_dir = "dataset/images/raw"
output_img_train = "dataset/images/train"
output_img_val = "dataset/images/val"
output_lbl_train = "dataset/labels/train"
output_lbl_val = "dataset/labels/val"

for folder in [output_img_train, output_img_val, output_lbl_train, output_lbl_val]:
    os.makedirs(folder, exist_ok=True)

images = []
for root, dirs, files in os.walk(base_dir):
    for file in files:
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            images.append(os.path.join(root, file))

random.shuffle(images)
split_index = int(0.8 * len(images))
train_images = images[:split_index]
val_images = images[split_index:]

def copy_files(image_list, img_dest, lbl_dest):
    for img_path in image_list:
        label_path = img_path.rsplit(".", 1)[0] + ".txt"

        shutil.copy(img_path, img_dest)
        if os.path.exists(label_path):
            shutil.copy(label_path, lbl_dest)

copy_files(train_images, output_img_train, output_lbl_train)
copy_files(val_images, output_img_val, output_lbl_val)

print("Dataset split complete!")
