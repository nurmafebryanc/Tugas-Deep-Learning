from flask import Flask, render_template, request, jsonify
import os
import random
import pandas as pd
import numpy as np

# tambahan untuk deteksi
from ultralytics import YOLO
import cv2
from werkzeug.utils import secure_filename

app = Flask(__name__, static_folder="static", template_folder="templates")

# ================== Config ==================
DATA_FILENAME = "Data Historis CUAN_Test2.csv"  # pastikan ada jika mau gunakan
UPLOAD_FILENAME = "uploaded.jpg"
OUTPUT_FILENAME = "detected.jpg"
ALLOWED_EXT = {'png','jpg','jpeg','bmp'}

# pastikan folder static ada
if not os.path.exists('static'):
    os.makedirs('static')

# ---------------- Dataset loader (tetap dari kode lama) ----------------
def load_dataset():
    if not os.path.exists(DATA_FILENAME):
        return None
    try:
        df = pd.read_csv(DATA_FILENAME, sep=';', engine='python')
        df.columns = [c.strip() for c in df.columns]
        for col in ['Open','High','Low','Close','Adj Close','Volume']:
            if col in df.columns:
                df[col] = df[col].astype(str).str.replace('%','').str.replace(',','').str.strip()
                df[col] = df[col].replace({'': np.nan, 'nan': np.nan})
                try:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                except Exception:
                    pass
        return df
    except Exception as e:
        print("Gagal load dataset:", e)
        return None

DATA_DF = load_dataset()

# ---------------- Load YOLO model sekali pada startup ----------------
# Jika belum punya yolov8n.pt, ultralytics otomatis akan mengunduhnya saat pertama kali dipakai.
try:
    MODEL = YOLO("yolov8n.pt")  # model ringan
    print("YOLO model loaded.")
except Exception as e:
    MODEL = None
    print("Gagal load YOLO model (akan coba saat request):", e)

# ---------------- Helper ----------------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in ALLOWED_EXT

# ---------------- Routes ----------------
@app.route('/')
def index():
    return render_template("index.html")

# API Kalkulator (tetap sama)
@app.route('/api/calc', methods=['POST'])
def api_calc():
    data = request.json or {}
    op = data.get('op')
    try:
        a = int(data.get('a', 0))
        b = int(data.get('b', 0))
    except Exception:
        return jsonify({'ok': False, 'error': 'a dan b harus integer 0 atau 1'}), 400

    if op == 'and':
        res = a & b
    elif op == 'or':
        res = a | b
    elif op == 'xor':
        res = a ^ b
    elif op == 'nand':
        res = (~(a & b)) & 1
    elif op == 'nor':
        res = (~(a | b)) & 1
    elif op == 'xnor':
        res = (~(a ^ b)) & 1
    else:
        return jsonify({'ok': False, 'error': 'Operator tidak dikenali!'}), 400

    return jsonify({'ok': True, 'result': int(res)})

# API Prediksi kata (tetap sama)
@app.route('/api/predict_word', methods=['POST'])
def api_predict_word():
    data = request.json or {}
    text = (data.get('text') or "").strip()
    if not text:
        return jsonify({'ok': False, 'error': 'Teks tidak boleh kosong!'}), 400

    possible_words = [
        "masa depan", "teknologi", "AI", "belajar", "inovasi",
        "menarik", "hebat", "sukses", "cerdas", "kreatif",
        "membangun", "tantangan", "solusi", "data", "algoritma"
    ]
    generated = " ".join(random.choices(possible_words, k=random.randint(3,6)))
    result = f"{text} {generated}"
    return jsonify({'ok': True, 'input': text, 'prediction': result})

# API Prediksi saham (tetap sama)
@app.route('/api/predict_stock', methods=['POST'])
def api_predict_stock():
    data = request.json or {}
    symbol = (data.get('symbol') or 'DUMMY').upper()
    try:
        days = int(data.get('days', 7))
    except Exception:
        days = 7
    if days < 1: days = 1
    if days > 60: days = 60

    if DATA_DF is not None and 'Close' in DATA_DF.columns:
        df = DATA_DF.copy().dropna(subset=['Close'])
        closes = df['Close'].values
        if len(closes) >= 2:
            returns = np.diff(closes) / closes[:-1]
            mean_return = np.nanmean(returns)
            std_return = np.nanstd(returns)
            last_close = float(closes[-1])
            preds = []
            actuals = list(closes[-min(len(closes), days):])
            base = last_close
            for i in range(days):
                step_return = mean_return + random.uniform(-0.5, 0.5) * std_return
                base = base * (1 + step_return)
                preds.append(round(base, 2))
            labels = [f"Hari ke-{i+1}" for i in range(days)]
            prediction_text = f"Harga prediksi terakhir: Rp {preds[-1]:,.2f}"
            return jsonify({
                "ok": True,
                "symbol": symbol,
                "model": data.get('model', 'MeanReturn'),
                "days": days,
                "prediction": prediction_text,
                "predictions": preds,
                "actual": [float(x) for x in actuals],
                "daysList": labels
            })

    base = float(data.get('base', 100.0))
    preds = [round(base + i * (random.uniform(0.5, 2.5)), 2) for i in range(days)]
    actual = [round(p + random.uniform(-3,3), 2) for p in preds]
    labels = [f"Hari ke-{i+1}" for i in range(days)]
    prediction_text = f"Harga prediksi terakhir: Rp {preds[-1]:,.2f}"
    return jsonify({
        "ok": True,
        "symbol": symbol,
        "model": data.get('model', 'Fallback'),
        "days": days,
        "prediction": prediction_text,
        "predictions": preds,
        "actual": actual,
        "daysList": labels
    })

# ---------------- API TUGAS 4: Deteksi Objek ----------------
@app.route('/api/detect_object', methods=['POST'])
def api_detect_object():
    global MODEL
    if 'file' not in request.files:
        return jsonify({'ok': False, 'error': 'Tidak ada file!'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'ok': False, 'error': 'Nama file kosong'}), 400

    if not allowed_file(file.filename):
        return jsonify({'ok': False, 'error': 'Ekstensi file tidak diizinkan'}), 400

    filename = secure_filename(UPLOAD_FILENAME)
    filepath = os.path.join('static', filename)
    file.save(filepath)

    # Load model jika belum berhasil di startup
    if MODEL is None:
        try:
            MODEL = YOLO("yolov8n.pt")
        except Exception as e:
            return jsonify({'ok': False, 'error': f'Gagal load model: {e}'}), 500

    # Baca gambar (cv2)
    img = cv2.imread(filepath)
    if img is None:
        return jsonify({'ok': False, 'error': 'Gagal membaca gambar yang diupload.'}), 500

    # jalankan deteksi
    try:
        results = MODEL(img)
    except Exception as e:
        return jsonify({'ok': False, 'error': f'Error saat inferensi: {e}'}), 500

    # gambar kotak pada image
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = MODEL.names[cls] if MODEL and MODEL.names and cls in MODEL.names else str(cls)

            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
            cv2.putText(img,
                        f"{label} {conf:.2f}",
                        (int(x1), int(y1)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0,255,0), 2)

    output_path = os.path.join('static', OUTPUT_FILENAME)
    cv2.imwrite(output_path, img)

    return jsonify({"ok": True, "img": f"/static/{OUTPUT_FILENAME}"})

# ---------------- Run server ----------------
if __name__ == '__main__':
    app.run(debug=True)
