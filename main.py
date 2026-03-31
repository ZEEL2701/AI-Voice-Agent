import sounddevice as sd
from scipy.io.wavfile import write
import whisper
from gtts import gTTS
import pygame
import os
import ollama

# Fix FFmpeg path
os.environ["PATH"] += os.pathsep + r"E:\AI VOICE AGENT\ffmpeg-8.1-essentials_build\bin"

# -----------------------------
# 1. Record Audio from Mic
# -----------------------------
def record_audio(filename="input.wav", duration=5, fs=44100):
    print("🎤 Recording... Speak now")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    write(filename, fs, recording)
    print("✅ Recording complete")


# -----------------------------
# 2. Speech to Text (Whisper)
# -----------------------------
def speech_to_text(audio_file="input.wav"):
    print("🧠 Converting speech to text...")
    model = whisper.load_model("base")  # or "tiny"
    result = model.transcribe(audio_file)
    return result["text"]


# -----------------------------
# 3. LLM Response (LLaMA via Ollama)
# -----------------------------
def get_ai_response(user_text):
    response = ollama.chat(
        model='phi',
        messages=[
            {
                "role": "system",
                "content": "You are a helpful AI assistant. Speak like a human. Keep answers short, clear, and conversational. Do not be robotic."
            },
            {
                "role": "user",
                "content": user_text
            }
        ]
    )
    
    return response['message']['content']


# -----------------------------
# 4. Text to Speech
# -----------------------------
def text_to_speech(text):
    print("🔊 Speaking response...")

    tts = gTTS(text=text, lang='en')
    tts.save("response.mp3")

    pygame.mixer.init()
    pygame.mixer.music.load("response.mp3")
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        continue

    pygame.mixer.quit()
    os.remove("response.mp3")


# -----------------------------
# 5. Main Voice Agent Loop
# -----------------------------
def voice_agent():
    record_audio()

    user_text = speech_to_text()
    print(f"🗣️ You said: {user_text}")

    response = get_ai_response(user_text)

    print(f"🤖 AI says: {response}")

    text_to_speech(response)


# -----------------------------
# Run Program
# -----------------------------
if __name__ == "__main__":
    voice_agent()