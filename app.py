import numpy as np, librosa, gradio as gr, keras
from scipy.fft import dct
import spaces

# Hugging Face ZeroGPU only starts if the app has at least one @spaces.GPU function.
# Our small model runs on the CPU, so this empty function is only there to pass that check.
@spaces.GPU(duration=1)
def zero_gpu_startup_check():
    return None

SAMPLE_RATE, WIN_LENGTH, HOP_LENGTH, N_FFT, N_FILTERS, N_LFCC = 16000, 320, 160, 512, 20, 20
settings = np.load("settings.npz")
MEAN, STD, THRESHOLD, MAX_FRAMES = settings["mean"], settings["std"], float(settings["threshold"]), int(settings["max_frames"])
SEGMENT = MAX_FRAMES * HOP_LENGTH      # 3 seconds of audio, the length the model was trained on
MAX_SEGMENTS = 20                      # check at most the first 60 seconds
model = keras.models.load_model("model.keras")

def make_linear_filterbank(n_filters, n_fft, sample_rate):
    bins = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    edges = np.linspace(0, sample_rate / 2, n_filters + 2)
    fb = np.zeros((n_filters, len(bins)), dtype=np.float32)
    for i in range(n_filters):
        l, c, r = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.maximum(0, np.minimum((bins - l) / (c - l), (r - bins) / (r - c)))
    return fb

FILTERBANK = make_linear_filterbank(N_FILTERS, N_FFT, SAMPLE_RATE)

def extract_lfcc(signal):
    spectrum = np.abs(librosa.stft(signal, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH, window="hamming")) ** 2
    lfcc = dct(np.log(FILTERBANK @ spectrum + 1e-10), type=2, axis=0, norm="ortho")[:N_LFCC]
    return np.vstack([lfcc, librosa.feature.delta(lfcc), librosa.feature.delta(lfcc, order=2)]).T.astype(np.float32)

def fix_length(f):
    return f[:MAX_FRAMES] if len(f) >= MAX_FRAMES else np.tile(f, (int(np.ceil(MAX_FRAMES / len(f))), 1))[:MAX_FRAMES]

def speech_segments(signal):
    # Cut silence at the start and end, split into 3-second parts, and drop parts that are almost silent.
    signal, _ = librosa.effects.trim(signal, top_db=30)
    if len(signal) <= SEGMENT:
        return [signal]
    parts = [signal[i:i + SEGMENT] for i in range(0, len(signal) - SEGMENT + 1, SEGMENT)][:MAX_SEGMENTS]
    loudness = np.array([np.sqrt(np.mean(p ** 2)) for p in parts])
    keep = [p for p, l in zip(parts, loudness) if l > 0.1 * loudness.max()]
    return keep or parts

def check_voice(audio_path):
    if audio_path is None:
        return None, "Please upload or record a voice clip."
    signal, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    if len(signal) < SAMPLE_RATE // 2:
        return None, "The clip is too short. Please use at least 1 second of speech."
    parts = speech_segments(signal)
    x = np.stack([(fix_length(extract_lfcc(p)) - MEAN) / STD for p in parts]).astype(np.float32)
    p_fake = np.clip(model.predict(x, verbose=0)[:, 0], 1e-7, 1 - 1e-7)
    scores = np.log(1 - p_fake) - np.log(p_fake)          # high score = real
    score = float(np.mean(scores))
    # Rescale so that 50% is exactly the model's decision line (the EER threshold from the dev set).
    fake_percent = float(1 / (1 + np.exp(score - THRESHOLD)))
    fake_parts = int(np.sum(scores < THRESHOLD))
    verdict = "Likely REAL human voice" if score >= THRESHOLD else "Likely AI-GENERATED (fake) voice"
    detail = f"Checked {len(parts)} part(s) of 3 seconds; {fake_parts} of them looked fake."
    return {"Fake": fake_percent, "Real": 1 - fake_percent}, verdict + "\n" + detail

demo = gr.Interface(
    fn=check_voice,
    inputs=gr.Audio(type="filepath", label="Upload or record a voice clip"),
    outputs=[gr.Label(label="Fake or real (50% = decision line)"), gr.Textbox(label="Verdict", lines=2)],
    title="Voice Deepfake Detector",
    description=("LFCC features + small CNN trained on ASVspoof 2019 LA. Long recordings are checked in 3-second parts "
                 "(first 60 seconds). A student project: results can be wrong, especially for noisy, phone-quality "
                 "or non-English audio, and for real voices recorded with microphones very different from the training data."),
)

if __name__ == "__main__":
    demo.launch()