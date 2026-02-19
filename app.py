import streamlit as st
import cv2
from ultralytics import YOLO
import speech_recognition as sr
import threading
import pyttsx3

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Vision Voice Assistant", layout="centered")
st.title("🤖 Vision Voice Assistant")

# ---------------- VOICE OUTPUT (NON-BLOCKING) ----------------
def speak(text):
    def run():
        engine = pyttsx3.init()
        engine.setProperty('rate', 170)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    threading.Thread(target=run, daemon=True).start()


# ---------------- LOAD YOLO MODEL (ONLY ONCE) ----------------
@st.cache_resource
def load_model():
    model = YOLO("runs/detect/train/weights/best.pt")
    return model

model = load_model()


# ---------------- INITIALIZE CAMERA ONCE ----------------
if "cap" not in st.session_state:
    st.session_state.cap = cv2.VideoCapture(0)


# ---------------- CLEAR CHAT BUTTON ----------------
col1, col2 = st.columns([4,1])
with col2:
    if st.button("🧹 Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# ---------------- CHAT HISTORY INIT ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------- DISPLAY CHAT HISTORY ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


# ---------------- VOICE OR TEXT INPUT ----------------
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
    user_text = st.chat_input("Type your message...")


# ---------------- HANDLE USER MESSAGE ----------------
if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})

    with st.chat_message("user"):
        st.write(user_text)

    response = ""

    # -------- OBJECT DETECTION TRIGGER --------
    if any(word in user_text.lower() for word in ["see", "front", "object", "what is"]):

        ret, frame = st.session_state.cap.read()

        if not ret:
            response = "Camera error. Please check your webcam."
        else:
            # Resize for faster detection
            frame = cv2.resize(frame, (416, 416))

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

            with st.chat_message("assistant"):
                st.image(frame, channels="BGR", width=320)

                if detected:
                    objects_text = ", ".join(detected)
                    response = f"I can see: {objects_text}."
                else:
                    response = "I don't see any known objects right now."

                st.write(response)

            speak(response)

    # -------- DEFAULT RESPONSE --------
    else:
        response = "Ask me about what is in front of the camera 👀"
        with st.chat_message("assistant"):
            st.write(response)
        speak(response)

    st.session_state.messages.append({"role": "assistant", "content": response})


# ---------------- CLEANUP (OPTIONAL SAFE RELEASE) ----------------
def release_camera():
    if "cap" in st.session_state:
        st.session_state.cap.release()








