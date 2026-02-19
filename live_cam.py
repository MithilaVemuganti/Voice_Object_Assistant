import streamlit as st
import cv2
from ultralytics import YOLO
import speech_recognition as sr
import threading
import pyttsx3

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Vision Voice Assistant", layout="centered")
st.title("🤖 Vision Voice Assistant")

# ---------------- VOICE OUTPUT ----------------
def speak(text):
    def run():
        engine = pyttsx3.init()
        engine.setProperty('rate', 170)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    threading.Thread(target=run, daemon=True).start()

# ---------------- LOAD YOLO MODEL ----------------
@st.cache_resource
def load_model():
    return YOLO("runs/detect/train/weights/best.pt")

model = load_model()

# ---------------- INIT CAMERA ----------------
if "cap" not in st.session_state:
    st.session_state.cap = cv2.VideoCapture(0)

# ---------------- LIVE CAMERA DISPLAY ----------------
frame_placeholder = st.empty()

ret, frame = st.session_state.cap.read()
if ret:
    frame = cv2.resize(frame, (640, 480))
    frame_placeholder.image(frame, channels="BGR")

# ---------------- CHAT HISTORY ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ---------------- VOICE BUTTON ----------------
user_text = None

if st.button("🎤 Speak"):
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("Listening...")
        audio = r.listen(source)

    try:
        user_text = r.recognize_google(audio)
    except:
        user_text = ""

else:
    user_text = st.chat_input("Ask me what is in front...")

# ---------------- WHEN USER ASKS ----------------
if user_text:

    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.write(user_text)

    response = ""

    # Trigger words
    if any(word in user_text.lower() for word in ["see", "front", "object", "what"]):

        ret, frame = st.session_state.cap.read()

        if not ret:
            response = "Camera error. Please check your webcam."
        else:
            frame = cv2.resize(frame, (640, 480))

            with st.spinner("🔍 Analyzing..."):
                results = model.predict(
                    frame,
                    imgsz=416,
                    conf=0.5,
                    verbose=False
                )

            detected = []

            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    name = model.names[cls_id]
                    if name not in detected:
                        detected.append(name)

                frame = r.plot()

            frame_placeholder.image(frame, channels="BGR")

            if detected:
                objects_text = ", ".join(detected)
                response = f"I can see: {objects_text}."
            else:
                response = "I don't see any known objects."

    else:
        response = "Ask me what is in front of the camera."

    # Display assistant response
    with st.chat_message("assistant"):
        st.write(response)

    speak(response)

    st.session_state.messages.append({"role": "assistant", "content": response})

# ---------------- CLEANUP ----------------
def release_camera():
    if "cap" in st.session_state:
        st.session_state.cap.release()

