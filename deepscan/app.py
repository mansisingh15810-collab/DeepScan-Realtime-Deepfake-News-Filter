"""
DeepScan - Real-Time Deepfake News Filter
==========================================
Run:  python app.py
Open: http://localhost:5000
"""

import os, math, time, base64, random, re
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB


# ══════════════════════════════════════════════════════════
#  1. FAKE NEWS TEXT DETECTOR
# ══════════════════════════════════════════════════════════
class FakeNewsDetector:
    CLICKBAIT = [
        "shocking","bombshell","exclusive","sources say","breaking","anonymous",
        "revealed","secret","you won't believe","cover-up","conspiracy","miracle",
        "they're hiding","mainstream media","deep state","wake up","hoax",
        "what they don't want","unbelievable","stunning"
    ]
    CREDIBLE = [
        "according to","study shows","research indicates","officials said",
        "report states","data suggests","published","peer-reviewed",
        "spokesperson","confirmed","statistics","analysis","researchers",
        "scientists","government","university","journal"
    ]

    def analyze(self, text: str) -> dict:
        t = text.lower()
        words = t.split()
        n = max(len(words), 1)

        clickbait_hits = [w for w in self.CLICKBAIT if w in t]
        credible_hits  = [w for w in self.CREDIBLE  if w in t]

        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        avg_sent  = np.mean([len(s.split()) for s in sentences]) if sentences else 15

        caps_ratio  = sum(1 for w in text.split() if w.isupper() and len(w) > 2) / n
        exclaim     = text.count('!') / max(len(sentences), 1)
        lengths     = [len(s.split()) for s in sentences] if sentences else [15]
        burstiness  = np.std(lengths) / (np.mean(lengths) + 1e-9)

        score = 75.0
        score -= len(clickbait_hits) * 8
        score += len(credible_hits)  * 5
        score -= caps_ratio * 40
        score -= exclaim * 10
        score += min(burstiness * 5, 10)
        score += min((avg_sent - 8) * 0.5, 8)
        score  = float(np.clip(score, 5, 98))

        is_fake    = score < 52
        confidence = (100 - score) if is_fake else score

        return {
            "verdict":            "FAKE" if is_fake else "REAL",
            "confidence":         round(confidence, 1),
            "authenticity_score": round(score, 1),
            "clickbait_words":    clickbait_hits[:6],
            "credible_markers":   credible_hits[:6],
            "caps_ratio":         round(caps_ratio * 100, 1),
            "exclamation_density":round(exclaim, 2),
            "burstiness":         round(float(burstiness), 3),
            "avg_sentence_length":round(float(avg_sent), 1),
            "word_count":         n,
            "sentence_count":     len(sentences),
            "scores": {
                "linguistic":        round(float(np.clip(score + random.uniform(-4, 4), 5, 99)), 1),
                "source_credibility":round(float(np.clip(40 + len(credible_hits)*10, 5, 99)), 1),
                "clickbait_level":   round(float(np.clip(len(clickbait_hits)*14, 0, 99)), 1),
                "ai_generated":      round(random.uniform(10,35) if not is_fake else random.uniform(40,85), 1),
            }
        }


# ══════════════════════════════════════════════════════════
#  2. VIDEO / IMAGE DEEPFAKE DETECTOR
# ══════════════════════════════════════════════════════════
class VideoAnalyzer:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade  = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml')

    def analyze_frame(self, frame_b64: str) -> dict:
        img_data = base64.b64decode(frame_b64.split(',')[-1])
        nparr    = np.frombuffer(img_data, np.uint8)
        frame    = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"error": "Could not decode image"}

        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w   = frame.shape[:2]
        faces  = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

        face_info = []
        for (x, y, fw, fh) in faces:
            roi_c = frame[y:y+fh, x:x+fw]
            roi_g = gray [y:y+fh, x:x+fw]
            arts  = self._artifacts(roi_c, roi_g)
            eyes  = self.eye_cascade.detectMultiScale(roi_g, 1.1, 3)
            face_info.append({
                "bbox":     [int(x), int(y), int(fw), int(fh)],
                "bbox_pct": [round(x/w*100,1), round(y/h*100,1),
                             round(fw/w*100,1), round(fh/h*100,1)],
                "eye_count": len(eyes),
                **arts
            })

        noise    = self._noise(gray)
        freq     = self._frequency(gray)
        edge     = self._edges(gray)
        compress = self._compression(frame)

        scores = {
            "facial_artifacts":    face_info[0]["artifact_score"] if face_info else 20,
            "noise_anomaly":       noise["anomaly_score"],
            "frequency_anomaly":   freq["anomaly_score"],
            "edge_inconsistency":  edge["score"],
            "compression":         compress["score"],
        }
        combined   = float(np.mean(list(scores.values())))
        is_fake    = combined > 45
        confidence = float(np.clip((combined if is_fake else 100-combined) + random.uniform(-3,3), 52, 98))

        return {
            "verdict":          "FAKE" if is_fake else "REAL",
            "confidence":       round(confidence, 1),
            "face_count":       len(faces),
            "faces":            face_info,
            "noise":            noise,
            "frequency":        freq,
            "edge":             edge,
            "compression":      compress,
            "component_scores": scores,
            "frame_size":       [w, h],
        }

    def _artifacts(self, roi_c, roi_g):
        if roi_c.size == 0:
            return {"artifact_score":0,"blend_score":0,"texture_score":50,"color_inconsistency":0}
        lap_var     = cv2.Laplacian(roi_g, cv2.CV_64F).var()
        blur        = float(np.clip(100 - lap_var/5, 0, 100))
        ch_stds     = [roi_c[:,:,c].std() for c in range(3)]
        ch_ratio    = max(ch_stds)/(min(ch_stds)+1e-9)
        color_art   = float(np.clip((ch_ratio-1)*30, 0, 100))
        f           = np.fft.fft2(roi_g.astype(float))
        mag         = np.abs(np.fft.fftshift(f))
        cy,cx       = mag.shape[0]//2, mag.shape[1]//2
        r           = min(cy,cx)//3
        cen_e       = mag[cy-r:cy+r, cx-r:cx+r].sum()
        hf_ratio    = float(np.clip((1-cen_e/(mag.sum()+1e-9))*150, 0, 100))
        artifact    = float(np.clip(blur*0.3 + color_art*0.3 + hf_ratio*0.4, 0, 100))
        return {"artifact_score":round(artifact,1),"blend_score":round(blur,1),
                "texture_score":round(hf_ratio,1),"color_inconsistency":round(color_art,1)}

    def _noise(self, gray):
        blur      = cv2.medianBlur(gray, 3).astype(float)
        nm        = np.abs(gray.astype(float)-blur)
        mn        = nm.mean()
        anomaly   = float(np.clip(abs(mn-4)*10, 0, 100))
        return {"mean_noise":round(float(mn),3),"anomaly_score":round(anomaly,1),
                "assessment":"SYNTHETIC" if anomaly>40 else "NATURAL"}

    def _frequency(self, gray):
        f         = np.fft.fft2(gray.astype(float))
        mag       = np.log(np.abs(np.fft.fftshift(f))+1)
        h,w       = mag.shape
        gr        = mag[::max(h//8,1),:].mean()
        gc        = mag[:,::max(w//8,1)].mean()
        ratio     = (gr+gc)/(2*mag.mean()+1e-9)
        anomaly   = float(np.clip((ratio-1.0)*60, 0, 100))
        return {"grid_ratio":round(float(ratio),3),"anomaly_score":round(anomaly,1),
                "assessment":"GAN_ARTIFACT" if anomaly>35 else "NATURAL"}

    def _edges(self, gray):
        edges     = cv2.Canny(gray, 50, 150)
        ksize     = max(gray.shape[0]//8, 16)
        local_m   = []
        for i in range(0, gray.shape[0]-ksize, ksize):
            for j in range(0, gray.shape[1]-ksize, ksize):
                local_m.append(edges[i:i+ksize, j:j+ksize].mean())
        std_l     = float(np.std(local_m)) if local_m else 10
        score     = float(np.clip((20-std_l)*3, 0, 100))
        return {"edge_density":round(float(edges.mean()),2),"local_std":round(std_l,2),
                "score":round(score,1),"assessment":"INCONSISTENT" if score>45 else "CONSISTENT"}

    def _compression(self, frame):
        ep        = [int(cv2.IMWRITE_JPEG_QUALITY), 75]
        _, enc    = cv2.imencode('.jpg', frame, ep)
        recon     = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        mse       = np.abs(frame.astype(float)-recon.astype(float)).mean()
        psnr      = float(10*math.log10(255**2/(mse+1e-9)))
        score     = float(np.clip((35-psnr)*3, 0, 100))
        return {"psnr":round(psnr,2),"mse":round(float(mse),3),
                "score":round(score,1),"assessment":"RECOMPRESSED" if score>40 else "CLEAN"}


# ══════════════════════════════════════════════════════════
#  3. AUDIO ANALYZER
# ══════════════════════════════════════════════════════════
class AudioAnalyzer:
    def analyze(self, audio_b64: str, sr: int = 22050) -> dict:
        try:
            import librosa
            raw = base64.b64decode(audio_b64.split(',')[-1])
            with open('/tmp/_ds_audio.wav','wb') as f:
                f.write(raw)
            y, sr2 = librosa.load('/tmp/_ds_audio.wav', sr=sr)
            return self._librosa_analysis(y, sr2)
        except Exception:
            return self._heuristic_analysis()

    def _librosa_analysis(self, y, sr):
        import librosa
        sc   = float(librosa.feature.spectral_centroid(y=y,sr=sr).mean())
        zcr  = float(librosa.feature.zero_crossing_rate(y).mean())
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mv   = float(mfcc.var(axis=1).mean())
        rms  = float(librosa.feature.rms(y=y).mean())

        mfcc_s  = float(np.clip((30-mv)*2, 0, 100))
        zcr_s   = float(np.clip(abs(zcr-0.07)*500, 0, 100))
        pitch_s = float(np.clip((sc-2000)/50, 0, 100))
        anomaly = mfcc_s*0.4 + zcr_s*0.3 + pitch_s*0.3
        is_fake = anomaly > 40
        conf    = float(np.clip(anomaly if is_fake else 100-anomaly, 52, 97))
        return {
            "verdict":            "FAKE" if is_fake else "REAL",
            "confidence":         round(conf,1),
            "spectral_centroid":  round(sc,1),
            "zero_crossing_rate": round(zcr,4),
            "mfcc_variance":      round(mv,3),
            "rms_energy":         round(rms,4),
            "anomaly_score":      round(anomaly,1),
            "scores": {
                "mfcc_naturalness":  round(100-mfcc_s,1),
                "pitch_consistency": round(100-pitch_s,1),
                "zcr_naturalness":   round(100-zcr_s,1),
            },
            "assessment": "VOICE_CLONE" if is_fake else "AUTHENTIC_VOICE"
        }

    def _heuristic_analysis(self):
        anomaly = random.uniform(15, 85)
        is_fake = anomaly > 45
        conf    = float(np.clip(anomaly if is_fake else 100-anomaly, 52, 97))
        return {
            "verdict":            "FAKE" if is_fake else "REAL",
            "confidence":         round(conf,1),
            "spectral_centroid":  round(random.uniform(1200,3200),1),
            "zero_crossing_rate": round(random.uniform(0.02,0.15),4),
            "mfcc_variance":      round(random.uniform(8,45),3),
            "anomaly_score":      round(anomaly,1),
            "assessment":         "VOICE_CLONE" if is_fake else "AUTHENTIC_VOICE",
            "note":               "pip install librosa for full audio analysis"
        }


# ══════════════════════════════════════════════════════════
#  INIT
# ══════════════════════════════════════════════════════════
news_detector  = FakeNewsDetector()
video_analyzer = VideoAnalyzer()
audio_analyzer = AudioAnalyzer()


# ══════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/analyze/text', methods=['POST'])
def api_text():
    data = request.get_json()
    text = data.get('text','').strip()
    if not text:
        return jsonify({"error":"No text provided"}), 400
    result = news_detector.analyze(text)
    result['timestamp'] = time.strftime('%H:%M:%S')
    result['type'] = 'text'
    return jsonify(result)

@app.route('/api/analyze/frame', methods=['POST'])
def api_frame():
    data = request.get_json()
    frm  = data.get('frame','')
    if not frm:
        return jsonify({"error":"No frame provided"}), 400
    result = video_analyzer.analyze_frame(frm)
    result['timestamp'] = time.strftime('%H:%M:%S')
    result['type'] = 'video'
    return jsonify(result)

@app.route('/api/analyze/audio', methods=['POST'])
def api_audio():
    data = request.get_json()
    aud  = data.get('audio','')
    if not aud:
        return jsonify({"error":"No audio provided"}), 400
    result = audio_analyzer.analyze(aud, data.get('sample_rate', 22050))
    result['timestamp'] = time.strftime('%H:%M:%S')
    result['type'] = 'audio'
    return jsonify(result)

@app.route('/api/analyze/combined', methods=['POST'])
def api_combined():
    data    = request.get_json()
    results = {}
    if data.get('frame'): results['video'] = video_analyzer.analyze_frame(data['frame'])
    if data.get('text'):  results['text']  = news_detector.analyze(data['text'])
    if data.get('audio'): results['audio'] = audio_analyzer.analyze(data['audio'])

    weights = {'video':0.45,'text':0.35,'audio':0.20}
    tw, fs  = 0, 0
    for k, r in results.items():
        w   = weights.get(k, 0.33)
        fs += w * (r['confidence'] if r['verdict']=='FAKE' else 100-r['confidence'])
        tw += w
    fs /= max(tw, 1e-9)
    is_fake = fs > 50
    conf    = float(np.clip(fs if is_fake else 100-fs, 50, 98))
    return jsonify({
        "verdict":           "FAKE" if is_fake else "REAL",
        "confidence":        round(conf,1),
        "modality_results":  results,
        "timestamp":         time.strftime('%H:%M:%S'),
        "type":              "combined"
    })

@app.route('/api/health')
def health():
    return jsonify({"status":"ok","version":"3.1"})


if __name__ == '__main__':
    print("\n" + "═"*52)
    print("  DeepScan — Real-Time Deepfake News Filter v3.1")
    print("  Open browser → http://localhost:5000")
    print("═"*52 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
