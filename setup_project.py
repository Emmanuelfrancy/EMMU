# setup_project.py
# ---------------------------------------------------------
# COPY THIS FILE -> SAVE AS setup_project.py -> RUN: python setup_project.py
# ---------------------------------------------------------
import os
import textwrap

# ─── PROJECT FILE CONTENTS ───
FILES = {

    # 1. Requirements
    "requirements.txt": textwrap.dedent("""\
        flask==3.0.3
        scikit-learn==1.5.0
        pandas==2.2.2
        numpy==1.26.4
        joblib==1.4.2
        gunicorn==22.0.0
    """),

    # 2. Training Script
    "train_model.py": textwrap.dedent("""\
        import pandas as pd
        import numpy as np
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, classification_report
        import joblib
        import os

        print("📥 Downloading Pima Indians Diabetes Dataset...")
        url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
        cols = ['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']
        
        try:
            df = pd.read_csv(url, names=cols)
        except Exception as e:
            print(f"❌ Download failed: {e}"); exit()

        # Fix zeros (missing values)
        zero_cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
        for c in zero_cols:
            df[c] = df[c].replace(0, np.nan)
            df[c].fillna(df[c].median(), inplace=True)

        X = df.drop('Outcome', axis=1)
        y = df['Outcome']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s  = scaler.transform(X_test)

        model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight='balanced')
        model.fit(X_train_s, y_train)

        acc = accuracy_score(y_test, model.predict(X_test_s))
        print(f"✅ Model Trained | Accuracy: {acc:.4f}")
        print(classification_report(y_test, model.predict(X_test_s)))

        os.makedirs('model', exist_ok=True)
        joblib.dump(model, 'model/diabetes_model.pkl')
        joblib.dump(scaler, 'model/scaler.pkl')
        joblib.dump(X.columns.tolist(), 'model/feature_order.pkl')
        print("💾 Artifacts saved to /model")
    """),

    # 3. Flask Backend
    "app.py": textwrap.dedent("""\
        from flask import Flask, request, jsonify, render_template
        import joblib, numpy as np, os

        app = Flask(__name__)
        MODEL_DIR = 'model'

        try:
            model = joblib.load(os.path.join(MODEL_DIR, 'diabetes_model.pkl'))
            scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
            feature_order = joblib.load(os.path.join(MODEL_DIR, 'feature_order.pkl'))
            print("✅ Model artifacts loaded.")
        except Exception as e:
            print(f"❌ Load Error: {e}"); model = scaler = feature_order = None

        @app.route('/')
        def home(): return render_template('index.html')

        @app.route('/predict', methods=['POST'])
        def predict():
            if not model: return jsonify({'error':'Model not loaded'}), 500
            try:
                data = request.get_json(force=True)
                if not all(f in data for f in feature_order): return jsonify({'error':'Missing fields'}), 400
                arr = np.array([[data[f] for f in feature_order]])
                arr_s = scaler.transform(arr)
                pred = int(model.predict(arr_s)[0])
                prob = round(float(model.predict_proba(arr_s)[0][1]) * 100, 2)
                return jsonify({'prediction': pred, 'probability': prob, 'label': 'High Risk' if pred else 'Low Risk'})
            except Exception as e:
                print(f"🔥 Error: {e}"); return jsonify({'error':'Prediction failed'}), 500

        if __name__ == '__main__':
            app.run(host='0.0.0.0', port=5000, debug=True)
    """),

    # 4. Frontend (HTML + CSS + JS in one file)
    "templates/index.html": textwrap.dedent("""\
        <!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"><title>Diabetes Predictor</title>
        <style>
        :root{--p:#2c3e50;--a:#e74c3c;--bg:#f4f6f9;--card:#fff;--txt:#333;--bd:#ddd;--ok:#27ae60}
        *{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,sans-serif}
        body{background:var(--bg);min-height:100vh;display:flex;justify-content:center;padding:2rem}
        .box{background:var(--card);padding:2.5rem;border-radius:12px;box-shadow:0 10px 25px #00000014;width:100%;max-width:500px}
        h1{text-align:center;color:var(--p);margin-bottom:.5rem;font-size:1.8rem}
        .sub{text-align:center;color:#666;margin-bottom:2rem;font-size:.95rem}
        .grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
        .fg{display:flex;flex-direction:column}
        .fw{grid-column:span 2}
        label{font-size:.75rem;font-weight:600;text-transform:uppercase;color:#555;margin-bottom:.3rem;letter-spacing:.5px}
        input{padding:.75rem;border:1px solid var(--bd);border-radius:6px;font-size:1rem;transition:border .2s,box-shadow .2s}
        input:focus{outline:none;border-color:var(--p);box-shadow:0 0 0 3px #2c3e5026}
        .btn{width:100%;padding:1rem;margin-top:1.5rem;background:var(--p);color:#fff;border:none;border-radius:6px;font-size:1rem;font-weight:600;cursor:pointer;transition:background .2s,transform .1s;position:relative}
        .btn:hover:not(:disabled){background:#1a252f}.btn:active:not(:disabled){transform:scale(.98)}
        .btn:disabled{background:#bdc3c7;cursor:not-allowed}
        .loader{border:3px solid #f3f3f3;border-top-color:var(--p);border-radius:50%;width:24px;height:24px;animation:spin 1s linear infinite;margin:auto;display:none}
        @keyframes spin{to{transform:rotate(360deg)}}
        .btn.loading .btntxt{display:none}.btn.loading .loader{display:block}
        .result{margin-top:2rem;padding:1.5rem;border-radius:8px;text-align:center;display:none;animation:pop .4s ease}
        .result.show{display:block}@keyframes pop{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
        .result.low{background:#e8f8f0;border:1px solid var(--ok)}
        .result.high{background:#fdf0ed;border:1px solid var(--a)}
        .meter{height:10px;background:#ecf0f1;border-radius:5px;overflow:hidden;margin:1rem 0}
        .fill{height:100%;width:0%;transition:width .8s cubic-bezier(.4,0,.2,1),background .3s;border-radius:5px}
        .prob{font-size:1.2rem;font-weight:700;margin-bottom:.5rem}
        .label{font-size:1.1rem;font-weight:600;text-transform:uppercase;letter-spacing:1px}
        .disc{font-size:.75rem;color:#888;margin-top:1.5rem;line-height:1.5;text-align:center}
        @media(max-width:480px){.grid{grid-template-columns:1fr}.fw{grid-column:span 1}.box{padding:1.5rem}}
        </style></head><body>
        <div class="box">
            <h1>🩺 Diabetes Risk Predictor</h1>
            <p class="sub">Enter patient metrics → Get instant probability. (Pima Dataset / Random Forest)</p>
            <form id="frm">
                <div class="grid">
                    <div class="fg"><label>Pregnancies</label><input type="number" name="Pregnancies" min=0 max=20 step=1 value=1 required></div>
                    <div class="fg"><label>Glucose (mg/dL)</label><input type="number" name="Glucose" min=40 max=300 step=1 value=120 required></div>
                    <div class="fg"><label>Blood Pressure (mm Hg)</label><input type="number" name="BloodPressure" min=30 max=150 step=1 value=70 required></div>
                    <div class="fg"><label>Skin Thickness (mm)</label><input type="number" name="SkinThickness" min=5 max=100 step=1 value=20 required></div>
                    <div class="fg"><label>Insulin (mu U/ml)</label><input type="number" name="Insulin" min=14 max=900 step=1 value=80 required></div>
                    <div class="fg"><label>BMI (kg/m²)</label><input type="number" name="BMI" min=15 max=70 step=0.1 value=32 required></div>
                    <div class="fg"><label>Diabetes Pedigree</label><input type="number" name="DiabetesPedigreeFunction" min=0.05 max=2.5 step=0.01 value=0.5 required></div>
                    <div class="fg"><label>Age</label><input type="number" name="Age" min=21 max=100 step=1 value=29 required></div>
                </div>
                <button class="btn" id="btn"><span class="btntxt">Predict Risk</span><div class="loader"></div></button>
            </form>
            <div class="result" id="res">
                <div class="meter"><div class="fill" id="fill"></div></div>
                <div class="prob" id="prob">--%</div>
                <div class="label" id="lbl">--</div>
            </div>
            <p class="disc">⚠️ <b>Disclaimer:</b> Educational demo only. Not a medical diagnosis. Consult a doctor.</p>
        </div>
        <script>
        const frm=document.getElementById('frm'),btn=document.getElementById('btn'),res=document.getElementById('res'),
              fill=document.getElementById('fill'),prob=document.getElementById('prob'),lbl=document.getElementById('lbl');
        frm.onsubmit=async e=>{e.preventDefault();btn.classList.add('loading');btn.disabled=!0;res.classList.remove('show','low','high');fill.style.width='0%';
            const data=Object.fromEntries(new FormData(frm).entries());
            try{
                const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
                const j=await r.json();if(!r.ok)throw new Error(j.error||'Server error');
                const high=j.prediction===1;res.classList.add('show',high?'high':'low');
                lbl.textContent=j.label;prob.textContent=j.probability+'%';
                prob.style.color=lbl.style.color=high?'var(--a)':'var(--ok)';
                requestAnimationFrame(()=>{fill.style.width=j.probability+'%';fill.style.background=high?'linear-gradient(90deg,#e74c3c,#c0392b)':'linear-gradient(90deg,#27ae60,#2ecc71)'});
            }catch(err){alert('Error: '+err.message);res.classList.remove('show')}
            finally{btn.classList.remove('loading');btn.disabled=!1}
        };
        </script></body></html>
    """),

    # 5. README
    "README.md": textwrap.dedent("""\
        # 🩺 Diabetes Predictor - Auto Generated
        ## Quick Start
        1. `python -m venv venv && source venv/bin/activate` (Win: `venv\\Scripts\\activate`)
        2. `pip install -r requirements.txt`
        3. `python train_model.py`  (creates `/model` folder)
        4. `python app.py`
        5. Open **http://127.0.0.1:5000**
    """)
}

# ─── GENERATOR LOGIC ───
def main():
    base = os.getcwd()
    print(f"🛠️  Generating project in: {base}\n")
    
    # Create templates dir
    os.makedirs(os.path.join(base, "templates"), exist_ok=True)
    os.makedirs(os.path.join(base, "model"), exist_ok=True)

    for rel_path, content in FILES.items():
        abs_path = os.path.join(base, rel_path)
        # Ensure parent dirs exist (for templates/index.html)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"✅ Created: {rel_path}")

    print("\n" + "="*50)
    print("🎉 PROJECT READY! Run these commands now:")
    print("="*50)
    print("python -m venv venv")
    print("source venv/bin/activate   # Windows: venv\\Scripts\\activate")
    print("pip install -r requirements.txt")
    print("python train_model.py")
    print("python app.py")
    print("\n🌐 Then open: http://127.0.0.1:5000")

if __name__ == "__main__":
    main()
