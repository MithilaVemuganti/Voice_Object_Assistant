import cv2
import os

image_dir = "dataset/images/raw"
classes = ["pen", "eraser", "bottle", "scale", "remote", "mobile"]

drawing = False
ix, iy = -1, -1
boxes = []
current_img = None
img_h, img_w = 1, 1


def draw_rectangle(event, x, y, flags, param):
    global ix, iy, drawing, boxes, current_img

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        temp = current_img.copy()
        cv2.rectangle(temp, (ix, iy), (x, y), (0, 255, 0), 2)
        cv2.imshow("Label Tool", temp)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        boxes.append([(ix, iy, x, y), None])
        cv2.rectangle(current_img, (ix, iy), (x, y), (0, 255, 0), 2)


def save_labels(path):
    with open(path, "w") as f:
        for (x1, y1, x2, y2), cls in boxes:
            if cls is None:
                continue
            xc = ((x1 + x2) / 2) / img_w
            yc = ((y1 + y2) / 2) / img_h
            w = abs(x2 - x1) / img_w
            h = abs(y2 - y1) / img_h
            f.write(f"{cls} {xc} {yc} {w} {h}\n")


# 🔍 Collect all images from subfolders
image_files = []
for root, dirs, files in os.walk(image_dir):
    for file in files:
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            image_files.append(os.path.join(root, file))

print(f"Found {len(image_files)} images")
if len(image_files) == 0:
    input("No images found. Press Enter to exit...")
    exit()

for img_path in image_files:
    print("Opening:", img_path)

    current_img = cv2.imread(img_path)
    if current_img is None:
        print("Failed to load image!")
        continue

    img_h, img_w = current_img.shape[:2]
    boxes = []

    cv2.namedWindow("Label Tool", cv2.WINDOW_NORMAL)
    cv2.imshow("Label Tool", current_img)
    cv2.setMouseCallback("Label Tool", draw_rectangle)

    label_path = img_path.rsplit(".", 1)[0] + ".txt"

    print("\nDraw box → Press class number → S to save → N next")
    for i, name in enumerate(classes):
        print(f"{i} = {name}")

    while True:
        cv2.imshow("Label Tool", current_img)
        key = cv2.waitKey(1) & 0xFF

        if key in [ord(str(i)) for i in range(len(classes))]:
            if boxes:
                boxes[-1][1] = int(chr(key))
                print("Class set:", classes[int(chr(key))])

        elif key == ord('s'):
            save_labels(label_path)
            print("Saved:", label_path)

        elif key == ord('r'):
            current_img = cv2.imread(img_path)
            boxes = []
            print("Reset boxes")

        elif key == ord('n'):
            break

cv2.destroyAllWindows()


