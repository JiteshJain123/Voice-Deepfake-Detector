# 🎙️ Voice Deepfake Detector

<h3 align="center">Detect the Difference Between Human and AI-Generated Speech</h3>

<p align="center">
  An audio deepfake detection system combining signal processing, LFCC feature extraction, and deep learning to identify potentially synthetic voices.
</p>

<p align="center">
  <a href="https://voice-deepfake-detector-vw3q.onrender.com/">
    <img src="https://img.shields.io/badge/🚀_Live_Demo-Try_Now-ff6b35?style=for-the-badge" alt="Live Demo">
  </a>
  <a href="https://github.com/JiteshJain123/Voice-Deepfake-Detector">
    <img src="https://img.shields.io/badge/GitHub-Source_Code-181717?style=for-the-badge&logo=github" alt="GitHub">
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python">
  <img src="https://img.shields.io/badge/TensorFlow-2.21-orange?style=flat-square&logo=tensorflow">
  <img src="https://img.shields.io/badge/Keras-CNN-red?style=flat-square&logo=keras">
  <img src="https://img.shields.io/badge/Gradio-Interface-ff7c00?style=flat-square">
  <img src="https://img.shields.io/badge/Deployment-Render-46e3b7?style=flat-square&logo=render">
</p>

---

## 🌐 Live Demo

<p align="center">
  <a href="https://voice-deepfake-detector-vw3q.onrender.com/">
    <img src="https://img.shields.io/badge/OPEN_LIVE_APPLICATION-Voice_Deepfake_Detector-6C63FF?style=for-the-badge" alt="Open Application">
  </a>
</p>

**Try it:** [voice-deepfake-detector-vw3q.onrender.com](https://voice-deepfake-detector-vw3q.onrender.com/)

Upload or record an audio sample and receive a prediction showing:

- Predicted classification: Real or Fake.
- Estimated Fake and Real probabilities.
- A verdict describing the prediction.
- Segment-level detection information.

> **Note:** The application is hosted on Render's free tier. It may take some time to start after a period of inactivity.

## 📌 About the Project

With rapid advancements in artificial intelligence, voice cloning and synthetic speech generation have become increasingly realistic. Distinguishing genuine human speech from AI-generated audio is now an important challenge in digital security and media authenticity.

**Voice Deepfake Detector** explores this problem using audio signal processing and machine learning.

The system extracts **Linear Frequency Cepstral Coefficients (LFCC)** from voice recordings and analyzes these features using a trained **Convolutional Neural Network (CNN)**.

The deployed application uses the trained CNN model to classify uploaded or recorded audio as likely real or AI-generated.

### 🎯 Project Objectives

- Explore audio-based deepfake detection techniques.
- Extract meaningful frequency and temporal characteristics from speech.
- Apply LFCC feature extraction for audio representation.
- Develop a CNN-based classification pipeline.
- Build an interactive web application for real-time user interaction.
- Evaluate the limitations of deepfake detection on real-world recordings.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🎤 Audio Input | Upload or record voice samples |
| 🔊 Audio Preprocessing | Convert audio to mono, 16 kHz |
| 🎵 Feature Extraction | Extract LFCC and temporal derivatives |
| 🧠 Deep Learning | CNN-based voice classification |
| ✂️ Segmentation | Analyze recordings in 3-second segments |
| 📊 Prediction Scores | Display estimated Real and Fake probabilities |
| 🌐 Interactive UI | User-friendly Gradio interface |
| ☁️ Cloud Deployment | Hosted on Render |

## 🏗️ System Architecture

The application follows an audio-processing and classification pipeline.

```text
                 AUDIO INPUT
                      |
                      ▼
              Audio Preprocessing
                FFmpeg / 16 kHz
                      |
                      ▼
               Audio Segmentation
                 3-second parts
                      |
                      ▼
              Frame Windowing
             20 ms frame / 10 ms hop
                      |
                      ▼
          Short-Time Fourier Transform
                     STFT
                      |
                      ▼
             Linear Filter Bank
                      |
                      ▼
              Logarithmic Energy
                      |
                      ▼
             LFCC Feature Extraction
                      |
                      ▼
              Delta + Delta-Delta
                      |
                      ▼
              Feature Normalization
                      |
                      ▼
                Trained CNN
                      |
                      ▼
              Prediction & Scoring
                      |
                ┌─────┴─────┐
                ▼           ▼
              REAL         FAKE
           Human Voice   AI-Generated
```

## 🔬 Audio Feature Extraction

The system transforms raw audio signals into numerical representations that capture useful frequency and temporal characteristics.

### Feature Extraction Pipeline

| Stage | Description |
|---|---|
| Audio Resampling | Converts audio to 16 kHz |
| Framing | Uses 20 ms windows |
| Hop Length | Uses 10 ms between consecutive frames |
| STFT | Extracts frequency-domain information |
| Linear Filter Bank | Applies 20 linearly spaced filters |
| Logarithm | Computes logarithmic filter-bank energies |
| DCT | Produces 20 LFCC coefficients |
| Delta | Captures first-order temporal changes |
| Delta-Delta | Captures second-order temporal changes |

### Final Feature Representation

The model uses 60 features per frame:

- 20 LFCC coefficients.
- 20 Delta coefficients.
- 20 Delta-Delta coefficients.

These features are normalized using the saved training statistics before being passed to the CNN.

## 🧠 Deep Learning Model

The deployed application uses a trained Convolutional Neural Network to learn discriminative patterns from LFCC feature representations.

### CNN Architecture

The experimental CNN architecture consists of:

- Convolutional layer with 16 filters.
- Convolutional layer with 32 filters.
- Convolutional layer with 64 filters.
- Convolutional layer with 64 filters.
- Global Average Pooling.
- Output layer for binary classification.

The reported experimental architecture contains approximately **60,993 trainable parameters**.

> **Deployment:** The current Gradio application loads `model.keras` and uses the CNN for inference. The GMM approach described in the experimental comparison is not part of the deployed inference pipeline.

## 🤖 Experimental Model Comparison

The project explores two approaches to audio deepfake detection.

### 1. LFCC + Gaussian Mixture Model (GMM)

A traditional statistical machine learning approach that models the distribution of extracted features for genuine and spoofed speech.

### 2. LFCC + Convolutional Neural Network (CNN)

A deep learning approach that learns discriminative patterns from LFCC feature matrices through convolutional layers.

The following results are reported from the project's experimental presentation.

### Experimental Results

Equal Error Rate (EER) is used to evaluate model performance. Lower EER indicates better performance at the equal-error operating point.

| Model | Known AI Systems | Unseen AI Systems |
|---|---:|---:|
| LFCC + GMM | 8.92% | 15.86% |
| LFCC + CNN | **0.95%** | **5.92%** |

### Key Observations

- The CNN achieved lower reported EER than the GMM on both test groups.
- The CNN showed improved performance on previously unseen synthesis systems compared with the GMM.
- Performance decreased on unseen AI-generation systems.
- Generalization to unfamiliar voice-generation techniques remains a significant challenge.

### External Real-World Evaluation

The project presentation also reports an additional evaluation using 24 external audio clips.

| Measurement | Result |
|---|---:|
| Synthetic clips detected as fake | 12 / 18 |
| Real clips correctly classified as real | 2 / 6 |

This small external evaluation highlights the difficulty of generalizing to different recording environments and microphones.

*These experimental figures are reported from the project's presentation and have not been independently reproduced in this repository. They should not be interpreted as guaranteed performance of the currently deployed application.*

## 📚 Dataset

The project uses the **ASVspoof 2019 Logical Access (LA)** dataset for voice spoofing and synthetic speech research.

The dataset contains genuine and spoofed speech samples, including samples generated using different spoofing systems.

### Dataset Characteristics

| Characteristic | Details |
|---|---|
| Dataset | ASVspoof 2019 LA |
| Audio Sampling Rate | 16 kHz |
| Speakers | 107 |
| Spoofing Systems | 19 |
| Training Systems | A01–A06 |
| Development Systems | A01–A06 |
| Evaluation Systems | A07–A19 |

### Dataset Splits

| Split | Real Clips | Fake Clips |
|---|---:|---:|
| Training | 2,580 | 22,800 |
| Development | 2,548 | 22,296 |
| Evaluation | 7,355 | 63,882 |

**Dataset Reference:** [ASVspoof 2019 LA – Zenodo](https://zenodo.org/records/6906306)

---

## 🛠️ Technology Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,tensorflow,github,vscode" alt="Technology Stack">
</p>

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Deep Learning | TensorFlow, Keras |
| Audio Processing | Librosa, FFmpeg |
| Numerical Computing | NumPy, SciPy |
| Signal Processing | STFT, DCT, LFCC |
| Machine Learning | CNN |
| Web Interface | Gradio |
| Deployment | Render |
| Version Control | Git, GitHub |

## 🚀 Getting Started

Follow these instructions to run the application locally.

### Prerequisites

Make sure you have installed:

- Python 3.12
- Git
- pip
- FFmpeg

### 1. Clone the Repository

```bash
git clone https://github.com/JiteshJain123/Voice-Deepfake-Detector.git

cd Voice-Deepfake-Detector
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

Install FFmpeg separately and make sure it is available in your system PATH.

### 5. Run the Application

```bash
python app.py
```

Open the local Gradio URL displayed in the terminal.

---

## ☁️ Deployment

The application is deployed using **Render**, with GitHub as the source repository.

| Configuration | Value |
|---|---|
| Hosting Platform | Render |
| Repository | GitHub |
| Runtime | Python 3.12 |
| Build Command | `apt-get update && apt-get install -y ffmpeg && pip install -r requirements.txt` |
| Start Command | `python app.py` |

### Deployment URL

[https://voice-deepfake-detector-vw3q.onrender.com/](https://voice-deepfake-detector-vw3q.onrender.com/)

## 📁 Project Structure

```text
Voice-Deepfake-Detector/
│
├── app.py              # Gradio application and CNN inference
├── model.keras         # Trained CNN model
├── settings.npz        # Feature normalization and threshold settings
├── requirements.txt    # Python dependencies
├── packages.txt        # System dependency reference
├── .python-version     # Python runtime version
├── .gitignore          # Git ignored files
└── README.md           # Project documentation
```

## ⚠️ Limitations

Although the application demonstrates an audio deepfake detection pipeline, it has several limitations:

- Predictions are estimates, not guaranteed proof of authenticity.
- Unseen voice-generation systems may reduce detection performance.
- Background noise, compression and phone-quality recordings can affect predictions.
- Different microphones and recording environments may influence classification.
- Genuine human voices may be incorrectly classified as fake.
- The model's output percentages are not necessarily statistically calibrated confidence scores.
- The reported experiments do not establish reliable performance across all languages, microphones or real-world conditions.

**Important:** Do not use this application as the sole basis for legal, financial, security or other high-stakes decisions.

## 🔮 Future Improvements

- Improve generalization to unseen voice-generation systems.
- Expand training data across different microphones and recording environments.
- Improve robustness against background noise and compression.
- Explore support for Hindi and additional languages.
- Experiment with larger pretrained audio models.
- Improve prediction calibration and reduce false positives.
- Conduct broader real-world evaluations.

## 👥 Contributors & Acknowledgements

This project was developed collaboratively by:

- **Mahendra Meena**
- **Jitesh Jain**
- **Dhruv Meena**

This repository builds upon the original project and its research. Original authorship, applicable licenses and copyright notices should be preserved. Individual contributions should be represented accurately.

## 📖 References

1. [ASVspoof 2019 Database](https://arxiv.org/abs/1911.01601)
2. [ASVspoof 2019 Challenge and Baselines](https://arxiv.org/abs/1904.05441)
3. [ASVspoof 2019 Dataset – Zenodo](https://zenodo.org/records/6906306)
4. [Does Audio Deepfake Detection Generalize?](https://arxiv.org/abs/2203.16263)
5. [Librosa Documentation](https://librosa.org/)
6. [TensorFlow Documentation](https://www.tensorflow.org/)
7. [Gradio Documentation](https://www.gradio.app/)
8. [Render Documentation](https://render.com/docs)

---

<p align="center">
  <b>🎙️ Voice Deepfake Detector</b>
  <br>
  <i>Exploring the intersection of audio signal processing and artificial intelligence.</i>
  <br><br>
  <a href="https://voice-deepfake-detector-vw3q.onrender.com/">Live Demo</a>
  &nbsp; • &nbsp;
  <a href="https://github.com/JiteshJain123/Voice-Deepfake-Detector">GitHub Repository</a>
</p>
