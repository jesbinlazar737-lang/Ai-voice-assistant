import numpy as np
import sounddevice as sd
import speech_recognition as sr
from resemblyzer import VoiceEncoder, preprocess_wav
import soundfile as sf
import os
import glob

# === Setup ===
r = sr.Recognizer()
encoder = VoiceEncoder()

# ---------- Beep Sound ----------
def beep():
    frequency = 1000  # Hz
    duration = 0.3    # seconds
    fs = 44100
    t = np.linspace(0, duration, int(fs * duration), False)
    tone = np.sin(frequency * t * 2 * np.pi)
    sd.play(tone, fs)
    sd.wait()

if __name__ == "__main__":
    print("🎙 Voice Enrollment Tool")

    # Step 1: How many samples
    num_samples = int(input("How many voice samples do you want to record? "))

    # Step 2: Folder for saving
    os.makedirs("voice_samples", exist_ok=True)

    # Step 3: Record samples
    for i in range(num_samples):
        name = f"sample_{i+1}"
        input(f"\nPress ENTER to start recording '{name}'...")
        beep()

        with sr.Microphone() as source:  # ✅ uses default mic
            print("Recording... Speak now")
            audio = r.listen(source)

        # Save raw audio as WAV
        wav_data = np.frombuffer(audio.get_wav_data(), np.int16).astype(np.float32) / 32768.0
        sf.write(f"voice_samples/{name}.wav", wav_data, 44100)  # save at 16kHz
        print(f"✅ Saved {name}.wav")

    # Step 4: Generate embeddings
    print("\n🔄 Generating embeddings...")
    embeddings = []
    for file in glob.glob("voice_samples/*.wav"):
        wav = preprocess_wav(file)
        emb = encoder.embed_utterance(wav)
        embeddings.append(emb)
        print(f"Processed {file}")

    # Step 5: Save embeddings
    np.save("owner_embeddings.npy", embeddings)
    print("🎯 Saved voiceprint as 'owner_embeddings.npy'")

    # Step 6: Optional cleanup
    delete = input("\nDo you want to delete raw voice samples? (y/n): ").lower()
    if delete == "y":
        for file in glob.glob("voice_samples/*.wav"):
            os.remove(file)
        print("🗑 Deleted raw voice samples.")

    print("✅ Enrollment complete! You can now run main.py")