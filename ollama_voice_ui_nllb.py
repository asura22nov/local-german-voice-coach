import os
import re
import wave
import numpy as np
import scipy.io.wavfile as wavfile
import requests
import gradio as gr
import ctranslate2
import transformers
from huggingface_hub import hf_hub_download, snapshot_download
from faster_whisper import WhisperModel
from piper.voice import PiperVoice

# --- 1. Auto-download Local Voice & Translation Models ---
PIPER_DIR = "models/piper"
VOICE_NAME = "de_DE-thorsten-medium"
os.makedirs(PIPER_DIR, exist_ok=True)

ONNX_PATH = hf_hub_download(
    repo_id="rhasspy/piper-voices",
    filename=f"de/de_DE/thorsten/medium/{VOICE_NAME}.onnx",
    local_dir=PIPER_DIR,
)
JSON_PATH = hf_hub_download(
    repo_id="rhasspy/piper-voices",
    filename=f"de/de_DE/thorsten/medium/{VOICE_NAME}.onnx.json",
    local_dir=PIPER_DIR,
)

print("Checking / downloading NLLB-200 INT8 fast translation model (~600 MB)...")
NLLB_DIR = snapshot_download(
    repo_id="mydubber-org/nllb-200-distilled-600M-ct2-int8",
    local_dir="models/nllb-int8",
)

# --- 2. Load Local Engines into RAM (~1.1 GB total on 16GB Dell Inspiron) ---
print("Loading Whisper STT, NLLB-200 Translator & Piper TTS into RAM...")
stt = WhisperModel("base", device="cpu", compute_type="int8", download_root="models/whisper")
tts = PiperVoice.load(ONNX_PATH)
nllb_translator = ctranslate2.Translator(NLLB_DIR, device="cpu", compute_type="int8")
nllb_tokenizer = transformers.AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")

OLLAMA_URL = "http://localhost:11434/api/chat"

COACH_PROMPT = (
    "You are an accurate German language coach (A2/B1). "
    "Do NOT invent errors if the user's German is already natural. "
    "Format strictly as:\n"
    "DE: <1 natural German reply + 1 short question about their daily schedule>\n"
    "TIP: <In ENGLISH ONLY: write 'Correct! Natural German.' if valid, or briefly explain the real grammar mistake>"
)

def load_wav_for_whisper(wav_path):
    """Read Gradio WAV directly with scipy + numpy to bypass PyAV."""
    sr, audio = wavfile.read(wav_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float32) / 2147483648.0
    else:
        audio = audio.astype(np.float32)
    if sr != 16000:
        num_samples = int(len(audio) * 16000 / sr)
        audio = np.interp(
            np.linspace(0, len(audio), num_samples, endpoint=False),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)
    return audio

def fast_nllb_translate(text, src_lang_code):
    """Sub-second CPU translation via CTranslate2 NLLB-200."""
    src = "deu_Latn" if src_lang_code == "de" else "eng_Latn"
    tgt = "eng_Latn" if src_lang_code == "de" else "deu_Latn"
    nllb_tokenizer.src_lang = src
    tokens = nllb_tokenizer.convert_ids_to_tokens(nllb_tokenizer.encode(text))
    res = nllb_translator.translate_batch([tokens], target_prefix=[[tgt]])
    return nllb_tokenizer.decode(nllb_tokenizer.convert_tokens_to_ids(res[0].hypotheses[0][1:]))

def extract_german_to_speak(reply_text, model_name):
    if model_name == "qwen3.5:4b":
        match = re.search(r"DE:\s*(.+)", reply_text)
        if match:
            return match.group(1).strip()
    return reply_text

def get_text(content):
    """Safely extract plain text from Gradio 6 chatbot history."""
    if isinstance(content, list):
        return " ".join(item.get("text", "") for item in content if isinstance(item, dict)).strip()
    return str(content)

def process_turn(audio_path, text_input, model_name, stt_lang, history, progress=gr.Progress()):
    history = history or []

    # 1. Transcribe voice or read text input
    progress(0.2, desc="🎙️ Transcribing...")
    if audio_path:
        lang = None if stt_lang == "Auto" else stt_lang
        audio_array = load_wav_for_whisper(audio_path)
        segments, _ = stt.transcribe(audio_array, language=lang)
        user_text = " ".join(seg.text for seg in segments).strip()
    else:
        user_text = (text_input or "").strip()

    if not user_text:
        return history, None, None, ""

    # 2. Route to Instant CPU Translator OR Ollama LLM
    is_translation_mode = model_name in ("NLLB-200 (Fast CPU)", "translategemma:latest")

    if model_name == "NLLB-200 (Fast CPU)":
        progress(0.5, desc="⚡ Translating instantly on CPU...")
        reply_text = fast_nllb_translate(user_text, stt_lang)
    else:
        if model_name == "translategemma:latest":
            target_lang = "English" if stt_lang == "de" else "German"
            prompt = (
                f"You are a professional translator. Translate the following text into natural {target_lang}. "
                f"Output ONLY the translation without explanations:\n\n{user_text}"
            )
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"num_predict": 120, "temperature": 0.2},
            }
        else:
            messages = [{"role": "system", "content": COACH_PROMPT}]
            for msg in history[-6:]:
                clean_txt = get_text(msg["content"])
                if not clean_txt.startswith("Ollama error:"):
                    messages.append({"role": msg["role"], "content": clean_txt})
            messages.append({"role": "user", "content": user_text})
            payload = {
                "model": model_name,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {"num_predict": 120, "temperature": 0.4},
            }

        progress(0.5, desc=f"🧠 Generating reply with {model_name}...")
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
            if not resp.ok:
                raise RuntimeError(f"{resp.status_code}: {resp.text}")
            reply_text = resp.json()["message"]["content"].strip()
        except Exception as e:
            reply_text = f"Ollama error: {e}"
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": reply_text})
            return history, None, None, ""

    # 3. Synthesize German voice reply (skip TTS when output is English)
    progress(0.85, desc="🔊 Generating German audio...")
    reply_wav = None
    if not (is_translation_mode and stt_lang == "de"):
        spoken_text = extract_german_to_speak(reply_text, model_name)
        reply_wav = "coach_reply.wav"
        with wave.open(reply_wav, "wb") as wf:
            if hasattr(tts, "synthesize_wav"):
                tts.synthesize_wav(spoken_text, wf)
            else:
                tts.synthesize(spoken_text, wf)

    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": reply_text})
    return history, reply_wav, None, ""

# --- 3. Gradio Interface ---
with gr.Blocks(title="Local German Voice Coach") as demo:
    gr.Markdown("## 🇩🇪 Local German Daily Schedule & Instant Translation Voice Coach")

    with gr.Row():
        model_choice = gr.Dropdown(
            choices=["qwen3.5:4b", "NLLB-200 (Fast CPU)", "translategemma:latest"],
            value="qwen3.5:4b",
            label="Mode / Model (Coach vs. Instant Translator)",
        )
        stt_lang = gr.Dropdown(
            choices=["de", "en", "Auto"],
            value="de",
            label="Input Language ('de' = German, 'en' = English)",
        )

    chatbot = gr.Chatbot(height=360, label="Coaching & Translation Session")
    audio_out = gr.Audio(label="Coach Voice Reply (German)", autoplay=True)

    with gr.Row():
        mic_in = gr.Audio(sources=["microphone"], type="filepath", format="wav", label="🎙️ Record Voice")
        txt_in = gr.Textbox(placeholder="Or type in German / English...", label="⌨️ Text Input", lines=2)

    with gr.Row():
        send_btn = gr.Button("Send / Check", variant="primary")
        clear_btn = gr.Button("Clear Session")

    send_btn.click(
        fn=process_turn,
        inputs=[mic_in, txt_in, model_choice, stt_lang, chatbot],
        outputs=[chatbot, audio_out, mic_in, txt_in],
    )
    txt_in.submit(
        fn=process_turn,
        inputs=[mic_in, txt_in, model_choice, stt_lang, chatbot],
        outputs=[chatbot, audio_out, mic_in, txt_in],
    )
    clear_btn.click(lambda: ([], None, None, ""), outputs=[chatbot, audio_out, mic_in, txt_in])

if __name__ == "__main__":
    demo.launch(inbrowser=True)