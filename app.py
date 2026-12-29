
import os
import numpy as np
import librosa
import gradio as gr
import keras
import subprocess
import tempfile

from scipy.fft import dct


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SAMPLE_RATE = 16000
WIN_LENGTH = 320
HOP_LENGTH = 160
N_FFT = 512
N_FILTERS = 20
N_LFCC = 20

SEGMENT_DURATION = 3
MAX_SEGMENTS = 20

SEGMENT = SAMPLE_RATE * SEGMENT_DURATION

# Render provides the PORT environment variable.
SERVER_NAME = "0.0.0.0"
SERVER_PORT = int(os.environ.get("PORT", 10000))

def load_audio(audio_path):
    with tempfile.TemporaryDirectory() as temp_dir:
        wav_path = os.path.join(temp_dir, "converted.wav")

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i", audio_path,
                "-ar", str(SAMPLE_RATE),
                "-ac", "1",
                wav_path
            ],
            check=True,
            capture_output=True
        )

        signal, _ = librosa.load(
            wav_path,
            sr=SAMPLE_RATE,
            mono=True
        )

    return signal

# --------------------------------------------------
# Load model and settings
# --------------------------------------------------

settings = np.load("settings.npz")

MEAN = settings["mean"]
STD = settings["std"]
THRESHOLD = float(settings["threshold"])
MAX_FRAMES = int(settings["max_frames"])

SEGMENT = MAX_FRAMES * HOP_LENGTH

model = keras.models.load_model("model.keras")


# --------------------------------------------------
# LFCC Feature Extraction
# --------------------------------------------------

def make_linear_filterbank(n_filters, n_fft, sample_rate):

    bins = np.linspace(
        0,
        sample_rate / 2,
        n_fft // 2 + 1
    )

    edges = np.linspace(
        0,
        sample_rate / 2,
        n_filters + 2
    )

    fb = np.zeros(
        (n_filters, len(bins)),
        dtype=np.float32
    )

    for i in range(n_filters):

        l, c, r = edges[i], edges[i + 1], edges[i + 2]

        fb[i] = np.maximum(
            0,
            np.minimum(
                (bins - l) / (c - l),
                (r - bins) / (r - c)
            )
        )

    return fb


FILTERBANK = make_linear_filterbank(
    N_FILTERS,
    N_FFT,
    SAMPLE_RATE
)


def extract_lfcc(signal):

    spectrum = np.abs(
        librosa.stft(
            signal,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            window="hamming"
        )
    ) ** 2

    lfcc = dct(
        np.log(FILTERBANK @ spectrum + 1e-10),
        type=2,
        axis=0,
        norm="ortho"
    )[:N_LFCC]

    delta = librosa.feature.delta(lfcc)

    delta_delta = librosa.feature.delta(
        lfcc,
        order=2
    )

    return np.vstack(
        [lfcc, delta, delta_delta]
    ).T.astype(np.float32)


# --------------------------------------------------
# Feature Length Normalization
# --------------------------------------------------

def fix_length(features):

    if len(features) >= MAX_FRAMES:
        return features[:MAX_FRAMES]

    return np.tile(
        features,
        (
            int(np.ceil(MAX_FRAMES / len(features))),
            1
        )
    )[:MAX_FRAMES]


# --------------------------------------------------
# Audio Segmentation
# --------------------------------------------------

def speech_segments(signal):

    signal, _ = librosa.effects.trim(
        signal,
        top_db=30
    )

    if len(signal) <= SEGMENT:
        return [signal]

    parts = [
        signal[i:i + SEGMENT]
        for i in range(
            0,
            len(signal) - SEGMENT + 1,
            SEGMENT
        )
    ][:MAX_SEGMENTS]

    loudness = np.array([
        np.sqrt(np.mean(part ** 2))
        for part in parts
    ])

    if len(loudness) == 0:
        return []

    keep = [
        part
        for part, level in zip(parts, loudness)
        if level > 0.1 * loudness.max()
    ]

    return keep or parts


# --------------------------------------------------
# Voice Deepfake Detection
# --------------------------------------------------

def check_voice(audio_path):

    if audio_path is None:
        return None, "Please upload or record a voice clip."

    try:

        signal = load_audio(audio_path)

        if len(signal) < SAMPLE_RATE // 2:
            return None, (
                "The clip is too short. "
                "Please use at least 1 second of speech."
            )

        parts = speech_segments(signal)

        if not parts:
            return None, "No usable speech segments found."

        features = [
            (
                fix_length(extract_lfcc(part)) - MEAN
            ) / STD
            for part in parts
        ]

        x = np.stack(features).astype(np.float32)

        predictions = model.predict(
            x,
            verbose=0
        )[:, 0]

        p_fake = np.clip(
            predictions,
            1e-7,
            1 - 1e-7
        )

        scores = (
            np.log(1 - p_fake) - np.log(p_fake)
        )

        score = float(np.mean(scores))

        fake_percent = float(
            1 / (1 + np.exp(score - THRESHOLD))
        )

        fake_parts = int(
            np.sum(scores < THRESHOLD)
        )

        verdict = (
            "Likely REAL human voice"
            if score >= THRESHOLD
            else "Likely AI-GENERATED (fake) voice"
        )

        detail = (
            f"Checked {len(parts)} part(s) of 3 seconds; "
            f"{fake_parts} of them looked fake."
        )

        return (
            {
                "Fake": fake_percent,
                "Real": 1 - fake_percent
            },
            verdict + "\n" + detail
        )

    except Exception as error:

        import traceback

        traceback.print_exc()

        return None, f"Error: {type(error).__name__}: {str(error)}"


# --------------------------------------------------
# Gradio Interface
# --------------------------------------------------

demo = gr.Interface(

    fn=check_voice,

    inputs=gr.Audio(
        type="filepath",
        label="Upload or record a voice clip"
    ),

    outputs=[
        gr.Label(
            label="Fake or real (50% = decision line)"
        ),
        gr.Textbox(
            label="Verdict",
            lines=2
        )
    ],

    title="Voice Deepfake Detector",

    description=(
        "LFCC features + small CNN trained on ASVspoof 2019 LA. "
        "Long recordings are checked in 3-second parts "
        "(first 60 seconds). "
        "A student project: results can be wrong, especially "
        "for noisy, phone-quality or non-English audio, "
        "and for real voices recorded with microphones "
        "very different from the training data."
    )
)


# --------------------------------------------------
# Launch Application (Render)
# --------------------------------------------------

if __name__ == "__main__":

    demo.launch(
        server_name=SERVER_NAME,
        server_port=SERVER_PORT,
        share=False
    )
