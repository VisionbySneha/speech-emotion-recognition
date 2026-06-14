import os, numpy as np, librosa, joblib, warnings
warnings.filterwarnings('ignore')
from flask import Flask, request, jsonify, render_template_string
import tensorflow as tf

app = Flask(__name__)

model = tf.keras.models.load_model('best_model.h5')
scaler = joblib.load('scaler.pkl')
le = joblib.load('label_encoder.pkl')

EMOTION_EMOJI = {'neutral':'😐','calm':'😌','happy':'😄','sad':'😢','angry':'😠','fearful':'😨','disgust':'🤢','surprised':'😲'}

def extract_features(file_path, sr=22050, n_mfcc=40, n_mels=128, duration=3.0):
    try:
        y, sr = librosa.load(file_path, sr=sr, duration=duration, mono=True)
        target_len = int(sr * duration)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        features = []
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        features.extend(np.mean(mfcc, axis=1)); features.extend(np.std(mfcc, axis=1))
        mfcc_delta = librosa.feature.delta(mfcc)
        features.extend(np.mean(mfcc_delta, axis=1)); features.extend(np.std(mfcc_delta, axis=1))
        stft = np.abs(librosa.stft(y))
        chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
        features.extend(np.mean(chroma, axis=1)); features.extend(np.std(chroma, axis=1))
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
        features.extend(np.mean(mel, axis=1)); features.extend(np.std(mel, axis=1))
        zcr = librosa.feature.zero_crossing_rate(y)
        features.append(np.mean(zcr)); features.append(np.std(zcr))
        rms = librosa.feature.rms(y=y)
        features.append(np.mean(rms)); features.append(np.std(rms))
        contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
        features.extend(np.mean(contrast, axis=1)); features.extend(np.std(contrast, axis=1))
        return np.array(features, dtype=np.float32)
    except Exception as e:
        print(f"Error: {e}"); return None

HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Speech Emotion Recognition</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',sans-serif;background:#1a1a2e;color:#eee;min-height:100vh;display:flex;align-items:center;justify-content:center}
.container{background:#16213e;border-radius:20px;padding:40px;max-width:620px;width:90%;box-shadow:0 20px 60px rgba(0,0,0,.5)}
h1{text-align:center;color:#e94560;font-size:2rem;margin-bottom:8px}
.subtitle{text-align:center;color:#888;margin-bottom:30px}
.upload-area{border:2px dashed #e94560;border-radius:12px;padding:30px;text-align:center;cursor:pointer;transition:.3s;background:rgba(233,69,96,.05)}
.upload-area:hover{background:rgba(233,69,96,.1)}
.upload-area input{display:none}
.upload-area label{cursor:pointer;color:#e94560;font-size:1.1rem}
.btn{background:linear-gradient(135deg,#e94560,#c62a47);color:#fff;border:none;padding:14px 40px;border-radius:30px;font-size:1rem;cursor:pointer;width:100%;margin-top:20px;transition:.2s}
.btn:hover{transform:translateY(-2px)}.btn:disabled{opacity:.5;cursor:not-allowed;transform:none}
.result{margin-top:30px;background:#0f3460;border-radius:12px;padding:25px;display:none}
.emoji{font-size:4rem;display:block;text-align:center;margin-bottom:10px}
.emotion-name{font-size:2rem;font-weight:bold;color:#e94560;text-transform:capitalize;text-align:center}
.confidence{color:#888;text-align:center;margin-top:5px}
.bar-item{margin-bottom:8px}.bar-label{display:flex;justify-content:space-between;font-size:.85rem;margin-bottom:3px}
.bar-bg{background:#1a1a2e;border-radius:10px;height:10px;overflow:hidden}
.bar-fill{height:100%;border-radius:10px;background:linear-gradient(90deg,#e94560,#ff6b8a);transition:width .8s ease}
.file-name{color:#aaa;margin-top:10px;font-size:.9rem}.loading{text-align:center;color:#e94560;margin-top:10px;display:none}
</style></head><body>
<div class="container">
  <h1>🎤 Emotion Detector</h1>
  <p class="subtitle">Upload speech audio (.wav/.mp3) to detect emotion</p>
  <div class="upload-area" onclick="document.getElementById('f').click()">
    <label>📁 Click to upload audio</label>
    <input type="file" id="f" accept=".wav,.mp3,.ogg,.flac" onchange="updateFile()"/>
    <p class="file-name" id="fn">No file selected</p>
  </div>
  <button class="btn" id="btn" onclick="predict()" disabled>Detect Emotion</button>
  <div class="loading" id="ld">⏳ Analyzing audio...</div>
  <div class="result" id="res">
    <span class="emoji" id="em">😐</span>
    <div class="emotion-name" id="en">-</div>
    <div class="confidence" id="cf"></div>
    <div id="bc" style="margin-top:20px"></div>
  </div>
</div>
<script>
const emojis={neutral:'😐',calm:'😌',happy:'😄',sad:'😢',angry:'😠',fearful:'😨',disgust:'🤢',surprised:'😲'};
function updateFile(){const f=document.getElementById('f').files[0];if(f){document.getElementById('fn').textContent=f.name;document.getElementById('btn').disabled=false;}}
async function predict(){
  const file=document.getElementById('f').files[0];if(!file)return;
  document.getElementById('ld').style.display='block';document.getElementById('res').style.display='none';document.getElementById('btn').disabled=true;
  const fd=new FormData();fd.append('file',file);
  try{
    const r=await fetch('/predict',{method:'POST',body:fd});const d=await r.json();
    if(d.error){alert(d.error);return;}
    document.getElementById('em').textContent=emojis[d.emotion]||'🎭';
    document.getElementById('en').textContent=d.emotion;
    document.getElementById('cf').textContent='Confidence: '+d.confidence;
    let h='';const s=Object.entries(d.probabilities).sort((a,b)=>b[1]-a[1]);
    for(const[e,p]of s){const pc=(p*100).toFixed(1);h+=`<div class="bar-item"><div class="bar-label"><span>${emojis[e]||''} ${e}</span><span>${pc}%</span></div><div class="bar-bg"><div class="bar-fill" style="width:${pc}%"></div></div></div>`;}
    document.getElementById('bc').innerHTML=h;document.getElementById('res').style.display='block';
  }catch(e){alert('Error: '+e.message);}
  finally{document.getElementById('ld').style.display='none';document.getElementById('btn').disabled=false;}
}
</script></body></html>"""

@app.route('/')
def index(): return HTML

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files: return jsonify({'error':'No file'}),400
    file = request.files['file']
    tmp = 'C:/temp_audio.wav'
    file.save(tmp)
    feats = extract_features(tmp)
    if feats is None: return jsonify({'error':'Could not process audio'}),400
    feats_scaled = scaler.transform(feats.reshape(1,-1))
    probs = model.predict(feats_scaled, verbose=0)[0]
    idx = np.argmax(probs)
    emotion = le.classes_[idx]
    os.remove(tmp)
    return jsonify({
        'emotion': emotion,
        'confidence': f"{probs[idx]*100:.1f}%",
        'probabilities': {le.classes_[i]: float(probs[i]) for i in range(len(le.classes_))},
        'emoji': EMOTION_EMOJI.get(emotion,'🎭')
    })

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)