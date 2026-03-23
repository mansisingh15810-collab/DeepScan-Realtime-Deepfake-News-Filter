╔══════════════════════════════════════════════════════════╗
║     DeepScan — Real-Time Deepfake News Filter v3.1      ║
║     6th Sem CSE Project                                  ║
╚══════════════════════════════════════════════════════════╝

HOW TO RUN
──────────
1. Install Python 3.9+ if not already installed

2. Open terminal in this folder (deepscan/) and run:

   pip install -r requirements.txt

3. Start the server:

   python app.py

4. Open your browser and go to:

   http://localhost:5000


FEATURES
────────
📷  CAMERA TAB
    - Click "Start Camera" to use your webcam
    - "Analyze" button sends current frame to backend
    - "Auto Mode" analyzes every 3 seconds automatically
    - Live face detection boxes with REAL/FAKE label
    - Shows confidence score on video overlay

📰  ARTICLE TAB
    - Paste any news article text
    - Detects: clickbait words, caps abuse, exclamation density
    - Measures: sentence burstiness, credibility markers
    - Shows: authenticity score + detailed metrics

🔗  URL TAB
    - Enter any news URL
    - Simulates: WHOIS check, SSL cert, domain age, fact-check DB

🎬  DEMO TAB
    - 4 pre-built scenarios: Political Deepfake, Real News,
      Voice Clone, AI-Generated Article
    - Perfect for faculty demonstrations (no camera needed)

SENSOR ARRAY (always visible)
──────────────────────────────
- Audio Forensics: spectral waveform + anomaly detection
- Metadata Forensics: compression / noise / timestamp checks
- Manipulation Heatmap: shows altered regions (red = suspicious)
- Frequency Analysis: GAN fingerprint detection


DETECTION ALGORITHMS
────────────────────
Video  → OpenCV face detection + Laplacian blur + FFT frequency
          analysis + compression PSNR + edge consistency

Text   → Clickbait word matching + BERT-style perplexity heuristics
          + sentence burstiness + caps/exclamation ratios

Audio  → librosa MFCC variance + zero crossing rate + spectral
          centroid + pitch contour analysis


PROJECT ARCHITECTURE
────────────────────
deepscan/
├── app.py               ← Flask backend + all detector classes
├── requirements.txt     ← Python dependencies
├── README.txt           ← This file
└── templates/
    └── index.html       ← Full frontend (HTML + CSS + JS)


API ENDPOINTS
─────────────
POST /api/analyze/frame    → Video frame analysis
POST /api/analyze/text     → News text analysis
POST /api/analyze/audio    → Audio clip analysis
POST /api/analyze/combined → Multi-modal fusion
GET  /api/health           → Server health check
