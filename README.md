<div align="center">

# 🎙️ Voice Deepfake Detector

### Is This Voice Real or AI-Generated?

An audio deepfake detection project that uses signal processing and machine learning to identify potentially AI-generated speech.

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/Gradio-6.32.0-orange?logo=gradio)](https://www.gradio.app/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![Hugging Face Spaces](https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face-yellow)](YOUR_HUGGING_FACE_SPACE_URL)

**[🚀 Try the Live Demo](YOUR_HUGGING_FACE_SPACE_URL) · [📂 GitHub Repository](YOUR_GITHUB_REPOSITORY_URL)**

</div>

---

## 📌 Overview

Voice cloning and AI-generated speech are becoming increasingly realistic. This project explores how audio signal processing and machine learning can help distinguish genuine human speech from synthetic voices.

The system extracts **Linear Frequency Cepstral Coefficients (LFCC)** from audio recordings and evaluates them using two approaches:

- **Gaussian Mixture Model (GMM):** A traditional statistical machine learning approach.
- **Convolutional Neural Network (CNN):** A deep learning approach that learns patterns from audio features.

The deployed Gradio application currently uses the trained CNN model to analyze uploaded or recorded voice clips.

## ✨ Features

- 🎤 Upload or record voice samples.
- 🔊 Process audio at a 16 kHz sampling rate.
- ✂️ Divide recordings into smaller overlapping frames and speech segments.
- 📊 Extract LFCC features and temporal derivatives.
- 🧠 Analyze audio using a trained CNN model.
- ⚖️ Display estimated real and fake probabilities.
- 🌐 Interactive web interface built with Gradio.

## 🏗️ System Workflow

```text
        Voice Recording
               │
               ▼
       Audio Preprocessing
               │
               ▼
        Frame Windowing
          20 ms frames
          10 ms hop
               │
               ▼
       Short-Time Fourier
       Transform (STFT)
               │
               ▼
       LFCC Feature Extraction
               │
               ▼
       Delta + Delta-Delta
               │
               ▼
        Trained CNN Model
               │
               ▼
       Prediction & Scoring
               │
          ┌────┴────┐
          ▼         ▼
        REAL      FAKE
      Human      AI-generated
       Voice        Voice
```

### Audio Feature Extraction

The signal-processing pipeline transforms raw audio into meaningful numerical representations.

| Stage | Description |
|---|---|
| Windowing | Divides audio into overlapping 20 ms frames. |
| STFT | Extracts frequency information from each frame. |
| Linear Filter Bank | Applies 20 linearly spaced frequency filters. |
| Logarithm | Converts filter-bank energies into a logarithmic representation. |
| DCT | Produces 20 LFCC coefficients. |
| Delta Features | Captures first- and second-order temporal changes. |

**Final representation:** 60 features per frame — 20 LFCC + 20 Delta + 20 Delta-Delta.

## 🤖 Models Compared

### 1. LFCC + GMM

The traditional approach uses separate Gaussian Mixture Models trained on real and fake voice features. The classification score compares how well the extracted features fit the two distributions.

### 2. LFCC + CNN

The deep learning approach learns discriminative patterns from LFCC feature matrices through convolutional layers.

The experimental CNN architecture uses:

- Convolutional layer with 16 filters
- Convolutional layer with 32 filters
- Convolutional layer with 64 filters
- Convolutional layer with 64 filters
- Global average pooling
- Output layer for fake-voice probability

The reported model contains approximately 60,993 trainable weights.

> **Deployment note:** The current web application loads `model.keras` and uses the CNN for inference. The GMM is included in the experimental model comparison.

## 📚 Dataset

Experiments were conducted using the **ASVspoof 2019 Logical Access (LA)** dataset.

| Dataset characteristic | Details |
|---|---|
| Speakers | 107 |
| AI voice-generation systems | 19 |
| Audio sampling rate | 16 kHz |
| Total clips | Approximately 121,000 |
| Training systems | A01–A06 |
| Development systems | A01–A06 |
| Evaluation systems | A07–A19 |

### Dataset splits

| Split | Real clips | Fake clips |
|---|---:|---:|
| Training | 2,580 | 22,800 |
| Development | 2,548 | 22,296 |
| Evaluation | 7,355 | 63,882 |

The evaluation split includes previously unseen AI-generation systems to examine generalization beyond the training systems.

**Dataset:** [ASVspoof 2019 LA — Zenodo](https://zenodo.org/records/6906306)

## 📈 Experimental Results

The project presentation reports the following Equal Error Rate (EER) results. Lower EER indicates better performance at the equal-error operating point.

| Model | Known AI systems | Unseen AI systems |
|---|---:|---:|
| LFCC + GMM | 8.92% | 15.86% |
| LFCC + CNN | **0.95%** | **5.92%** |

### Key observations

- The CNN achieved lower EER than the GMM on both reported test groups.
- On unseen AI systems, the CNN achieved approximately 2.7× lower EER than the GMM.
- CNN EER increased from 0.95% on known systems to 5.92% on unseen systems.
- Generalization to unfamiliar synthesis systems remains an important challenge.

### External real-world check

The presentation also reports an additional evaluation on 24 external audio clips:

| Measurement | Result |
|---|---:|
| Synthetic clips detected as fake | 12 of 18 |
| Real clips classified as real | 2 of 6 |

This small external test illustrates that recording conditions and microphone differences can significantly affect detection.

*These results are reported from the project's experiments and have not been independently reproduced in this repository.*

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Deep learning | TensorFlow, Keras |
| Audio processing | Librosa |
| Numerical computing | NumPy, SciPy |
| Signal processing | STFT, DCT, LFCC |
| Machine learning | GMM, CNN |
| Web interface | Gradio |
| Deployment | Hugging Face Spaces |
| Version control | Git, GitHub |

## 🚀 Run Locally

### Prerequisites

- Python 3.12
- Git
- pip

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Voice-Deepfake-Detector
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Start the application

```bash
python app.py
```

Open the local Gradio URL displayed in your terminal.

> Note: Local execution requires compatible TensorFlow native binaries and system security permissions. If Windows blocks a native library, use an approved environment or the hosted Space.

## 📁 Project Structure

```text
Voice-Deepfake-Detector/
│
├── app.py              # Gradio application and CNN inference
├── model.keras         # Trained CNN model
├── settings.npz        # Feature normalization and threshold settings
├── requirements.txt    # Python dependencies
├── packages.txt        # System-level dependencies
├── README.md           # Project documentation
└── .gitignore          # Git ignored files
```

## ⚠️ Limitations

- The detector provides estimates, not guaranteed proof of authenticity.
- Unseen voice-generation systems may reduce detection performance.
- Background noise and phone-quality audio can affect predictions.
- Microphone and recording-environment differences can influence classification.
- The external evaluation indicates that genuine voices recorded in environments unlike the training studio may be misclassified.
- The reported experiments do not establish reliable performance across every language, microphone or real-world scenario.

**Do not use this application as the sole basis for legal, financial, security or other high-stakes decisions.**

## 🔮 Future Improvements

- Improve generalization to unseen voice-generation systems.
- Expand training data across microphones and recording environments.
- Add support for Hindi and additional languages.
- Improve robustness against noise and compression.
- Explore larger pretrained audio models.
- Conduct broader external evaluations.

## 👥 Contributors & Acknowledgements

This project was developed collaboratively by:

- Mahendra Meena
- Jitesh Jain
- Dhruv Meena

This repository builds upon the original project and its research. Original authorship, applicable licenses and copyright notices should be preserved. Individual contributions should be described accurately.

## 📖 References

1. Wang et al. — [ASVspoof 2019 Database](https://arxiv.org/abs/1911.01601)
2. Todisco et al. — [ASVspoof 2019 Challenge and Baselines](https://arxiv.org/abs/1904.05441)
3. [ASVspoof 2019 Dataset — Zenodo](https://zenodo.org/records/6906306)
4. Müller et al. — [Does Audio Deepfake Detection Generalize?](https://arxiv.org/abs/2203.16263)
5. [Librosa Documentation](https://librosa.org/)
6. [TensorFlow Documentation](https://www.tensorflow.org/)
7. [Gradio Documentation](https://www.gradio.app/)

---

<div align="center">

**Built for exploring audio signal processing and AI-generated speech detection.**

🎙️ Voice Deepfake Detector

</div>
