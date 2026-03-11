import os
import uuid
import webbrowser
import threading
import requests
import numpy as np
import tkinter as tk
from tkinter import Canvas, Frame, Scrollbar
from tkinter import font as tkFont

import speech_recognition as sr
import pyttsx3
from resemblyzer import VoiceEncoder, preprocess_wav

# =====================================================
# VOICE AUTHENTICATION
# =====================================================
encoder = VoiceEncoder()

if os.path.exists("owner_embeddings.npy"):
    owner_embeddings = np.load("owner_embeddings.npy", allow_pickle=True)
else:
    print("⚠ No owner enrolled. Run enroll_owner.py first.")
    exit()

def is_owner(audio_path, threshold=0.65):
    wav = preprocess_wav(audio_path)
    test_embed = encoder.embed_utterance(wav)
    similarities = [np.inner(test_embed, emb) for emb in owner_embeddings]
    avg_similarity = np.mean(similarities)
    print(f"🔎 Voice match score: {avg_similarity:.2f}")
    return avg_similarity >= threshold

# =====================================================
# GROQ API
# =====================================================
GROQ_API_KEY = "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"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

def get_llama3_response(user_input):
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "system", "content": "You are a helpful and friendly assistant."},
            {"role": "user", "content": user_input}
        ],
        "temperature": 0.7,
        "max_tokens": 150
    }

    try:
        r = requests.post(GROQ_API_URL, json=payload, headers=headers)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"⚠ Error: {e}"

# =====================================================
# TEXT TO SPEECH (NON-BLOCKING)
# =====================================================
engine = pyttsx3.init()
engine.setProperty("rate", 170)
engine.setProperty("volume", 1.0)

def speak_text(text):
    def run():
        engine.stop()
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run, daemon=True).start()

def stop_speaking():
    engine.stop()

# =====================================================
# COMMAND HANDLER
# =====================================================
def get_bot_response(user_input):
    websites = {
        "youtube": "https://www.youtube.com",
        "google": "https://www.google.com",
        "gmail": "https://mail.google.com",
        "instagram": "https://www.instagram.com",
        "whatsapp": "https://web.whatsapp.com",
        "github": "https://github.com",
        "amazon": "https://www.amazon.in",
        "flipkart": "https://www.flipkart.com",
        "netflix": "https://www.netflix.com",
        "spotify": "https://www.spotify.com"
    }

    text = user_input.lower()
    for key, url in websites.items():
        if f"open {key}" in text or f"launch {key}" in text:
            webbrowser.open(url)
            return f"Opening {key}"

    return get_llama3_response(user_input)

# =====================================================
# VOICE INPUT
# =====================================================
def listen_to_user():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source, duration=1)
        add_message("Bot", "🎙 Listening...", "bot")

        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=6)
            filename = f"temp_{uuid.uuid4().hex}.wav"

            with open(filename, "wb") as f:
                f.write(audio.get_wav_data())

            user_input = recognizer.recognize_google(audio)

            if not is_owner(filename):
                os.remove(filename)
                return "⚠ Access denied. Voice not recognized."

            os.remove(filename)
            add_message("You", user_input, "user")
            return user_input

        except sr.UnknownValueError:
            return "⚠ Could not understand speech."
        except sr.WaitTimeoutError:
            return "⚠ Listening timeout."
        except sr.RequestError:
            return "⚠ Network error."

def process_voice_command():
    user_input = listen_to_user()
    if user_input.startswith("⚠"):
        add_message("Bot", user_input, "bot")
        return

    response = get_bot_response(user_input)
    add_message("Bot", response, "bot")
    speak_text(response)

# =====================================================
# CHAT UI
# =====================================================
def add_message(sender, message, tag):
    bubble = Frame(chat_frame, bg="#F9F9F9", pady=5)

    if tag == "user":
        bubble.pack(anchor="e", padx=10)
        bg = "#D0EFFF"
        justify = "right"
    else:
        bubble.pack(anchor="w", padx=10)
        bg = "#E4E4E4"
        justify = "left"

    msg = tk.Label(
        bubble,
        text=message,
        font=chat_font,
        bg=bg,
        wraplength=1000,
        justify=justify,
        padx=10,
        pady=5
    )
    msg.pack()

    chat_frame.update_idletasks()
    canvas.configure(scrollregion=canvas.bbox("all"))
    canvas.yview_moveto(1.0)

def on_mousewheel(event):
    canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

# =====================================================
# MAIN WINDOW
# =====================================================
root = tk.Tk()
root.title("🎙 AI BOT")
root.geometry("1200x750")   
root.resizable(False, False)

header_font = tkFont.Font(size=16, weight="bold")
chat_font = tkFont.Font(size=12)

tk.Label(
    root,
    text="🎙 Voice Assistant",
    font=header_font,
    bg="#4A90E2",
    fg="white",
    pady=10
).pack(fill=tk.X)

chat_container = Frame(root)
chat_container.pack(fill=tk.BOTH, expand=True)

canvas = Canvas(chat_container, bg="#F9F9F9")
scrollbar = Scrollbar(chat_container, command=canvas.yview)
chat_frame = Frame(canvas, bg="#F9F9F9")

chat_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
canvas.create_window((0, 0), window=chat_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

canvas.bind_all("<MouseWheel>", on_mousewheel)

# =====================================================
# VOICE CONTROLS ONLY
# =====================================================
control_frame = Frame(root)
control_frame.pack(fill=tk.X, padx=10, pady=10)

tk.Button(
    control_frame,
    text="🎤 Speak",
    font=chat_font,
    command=process_voice_command
).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=5)

tk.Button(
    control_frame,
    text="⏹ Stop",
    font=chat_font,
    bg="#D9534F",
    fg="white",
    command=stop_speaking
).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=5)

root.mainloop()
