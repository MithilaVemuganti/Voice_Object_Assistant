import streamlit as st
from gtts import gTTS
from playsound import playsound
import tempfile
import cv2
from ultralytics import YOLO
import speech_recognition as sr
import threading
import pyttsx3
import time
import os
import base64


# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Vision Voice Assistant", layout="centered")
st.title("🤖 Vision Voice Assistant")

# ---------------- LANGUAGE SELECTOR ----------------
language = st.radio(
    "🌐 Choose Language",
    ["English", "Telugu"],
    horizontal=True
)

# ---------------- VOICE OUTPUT ----------------
def speak(text, lang="English"):
    try:
        # Choose language code
        language_code = "te" if lang.lower() == "telugu" else "en"

        # Generate TTS
        tts = gTTS(text=str(text), lang=language_code)

        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
            tts.save(tmp_file.name)
            tmp_path = tmp_file.name

        # Convert audio to base64 for autoplay in Streamlit
        with open(tmp_path, "rb") as f:
            audio_bytes = f.read()
        audio_b64 = base64.b64encode(audio_bytes).decode()

        # Inject HTML audio that auto-plays
        audio_html = f"""
        <audio autoplay>
            <source src="data:audio/mp3;base64,{audio_b64}" type="audio/mp3">
        </audio>
        """
        st.markdown(audio_html, unsafe_allow_html=True)

        # Remove temp file
        os.remove(tmp_path)

    except Exception as e:
        st.error(f"TTS error: {e}")


# ---------------- LOAD YOLO MODEL ----------------
@st.cache_resource
def load_model():
    return YOLO("runs/detect/train/weights/best.pt")

model = load_model()

# ---------------- INIT CAMERA ----------------
if "cap" not in st.session_state:
    st.session_state.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# ---------------- LIVE CAMERA DISPLAY ----------------
frame_placeholder = st.empty()

ret, frame = st.session_state.cap.read()
if ret:
    frame = cv2.resize(frame, (640, 480))
    frame_placeholder.image(frame, channels="BGR", width=400)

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
        if language == "Telugu":
            user_text = r.recognize_google(audio, language="te-IN")
        else:
            user_text = r.recognize_google(audio, language="en-US")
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

    # Trigger words for detection
    trigger_words_en = ["see", "front", "object", "what"]
    trigger_words_te = ["ఏముంది", "ముందు", "చూడు", "ఏవి"]

    detect_request = (
        any(word in user_text.lower() for word in trigger_words_en)
        if language == "English"
        else any(word in user_text for word in trigger_words_te)
    )

    if detect_request:

        ret, frame = st.session_state.cap.read()

        if not ret:
            response = "Camera error." if language == "English" else "కెమెరా పనిచేయడం లేదు."
        else:
            frame = cv2.resize(frame, (640, 480))

            with st.spinner("🔍 Analyzing..." if language == "English" else "🔍 పరిశీలిస్తోంది..."):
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

            frame_placeholder.image(frame, channels="BGR", width=400)

            if detected:
                objects_text = ", ".join(detected)
                response = (
                    f"I can see: {objects_text}."
                    if language == "English"
                    else f"నా ముందున్నవి: {objects_text}"
                )
            else:
                response = (
                    "I don't see any known objects."
                    if language == "English"
                    else "నాకు తెలిసిన వస్తువులు కనిపించడం లేదు."
                )

    else:
        response = (
            "Ask me what is in front of the camera."
            if language == "English"
            else "కెమెరా ముందు ఏముంది అని అడగండి."
        )

    # Display assistant response
    with st.chat_message("assistant"):
        st.write(response)

    speak(response, language)

    st.session_state.messages.append({"role": "assistant", "content": response})


# ---------------- CLEANUP ----------------
def release_camera():
    if "cap" in st.session_state:
        st.session_state.cap.release()


