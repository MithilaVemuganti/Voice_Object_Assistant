import cv2
import os

# 🔁 Change this for each object you want to collect
object_name = "bottle"   # example: pen / eraser / bottle

save_path = f"dataset/images/raw/{object_name}"
os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)

count = len(os.listdir(save_path))  # continue numbering if folder already has images

print("📸 Press SPACE to capture image")
print("❌ Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not working")
        break

    # Display info on screen
    cv2.putText(frame, f"Object: {object_name}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Captured: {count}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("YOLO Image Capture", frame)

    key = cv2.waitKey(1) & 0xFF

    # SPACE = capture image
    if key == ord(' '):
        img_name = os.path.join(save_path, f"{object_name}_{count}.jpg")
        cv2.imwrite(img_name, frame)
        print(f"✅ Saved: {img_name}")
        count += 1

    # Q = quit
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
