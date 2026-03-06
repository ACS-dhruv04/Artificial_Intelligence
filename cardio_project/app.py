"""
Cardiovascular Disease Prediction — Flask App with MySQL
"""

from flask import (Flask, render_template, request, redirect, url_for,
                   session, jsonify, flash)
import os, json, joblib, numpy as np
from datetime import datetime
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash
from database import get_connection, init_db
from config import Config

app = Flask(__name__)
app.config.from_object(Config)
app.secret_key = Config.SECRET_KEY

BASE       = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, 'models')

# ── Load ML assets ─────────────────────────────────────────────────────────────
def load_ml():
    try:
        scaler       = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
        feature_cols = joblib.load(os.path.join(MODELS_DIR, 'feature_cols.pkl'))
        best_model   = joblib.load(os.path.join(MODELS_DIR, 'best_model.pkl'))
        best_name    = joblib.load(os.path.join(MODELS_DIR, 'best_model_name.pkl'))

        model_files  = {
            'SVM':                 'svm.pkl',
            'KNN':                 'knn.pkl',
            'Decision Tree':       'decision_tree.pkl',
            'Logistic Regression': 'logistic_regression.pkl',
            'Random Forest':       'random_forest.pkl',
        }
        all_models = {}
        for name, fname in model_files.items():
            p = os.path.join(MODELS_DIR, fname)
            if os.path.exists(p):
                all_models[name] = joblib.load(p)

        return scaler, feature_cols, best_model, best_name, all_models
    except Exception as e:
        print(f'⚠  ML assets not loaded: {e}')
        print('   Run  python train_models.py  first!')
        return None, None, None, None, {}

scaler, feature_cols, best_model, best_name, all_models = load_ml()

with open(os.path.join(BASE,'static','model_results.json')) as f:
    model_results = json.load(f)

PLOT_LIST = sorted([
    f for f in os.listdir(os.path.join(BASE,'static','images','plots'))
    if f.endswith('.png')
])

# ── Helpers ────────────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in first.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

def risk_level(prob):
    if prob < 0.30: return 'Low',    '#3fb950'
    if prob < 0.55: return 'Medium', '#ffa657'
    if prob < 0.75: return 'High',   '#f78166'
    return 'Very High', '#ff4444'

# ── Auth Routes ────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return redirect(url_for('dashboard') if 'user_id' in session else url_for('login'))

@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        username = request.form['username'].strip()
        email    = request.form['email'].strip()
        password = request.form['password']
        if not username or not email or not password:
            flash('All fields are required.', 'danger')
            return render_template('register.html')
        hashed = generate_password_hash(password)
        try:
            conn = get_connection(); cur = conn.cursor()
            cur.execute("INSERT INTO users (username,email,password) VALUES (%s,%s,%s)",
                        (username, email, hashed))
            conn.close()
            flash('Registration successful! Please log in.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            flash('Username or email already exists.', 'danger')
    return render_template('register.html')

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        try:
            conn = get_connection(); cur = conn.cursor(dictionary=True)
            cur.execute("SELECT * FROM users WHERE username=%s", (username,))
            user = cur.fetchone(); conn.close()
            if user and check_password_hash(user['password'], password):
                session['user_id']  = user['id']
                session['username'] = user['username']
                return redirect(url_for('dashboard'))
            flash('Invalid credentials.', 'danger')
        except Exception as e:
            flash(f'DB error: {e}', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

# ── Main Pages ─────────────────────────────────────────────────────────────────
@app.route('/dashboard')
@login_required
def dashboard():
    try:
        conn = get_connection(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT COUNT(*) AS total FROM predictions WHERE user_id=%s",
                    (session['user_id'],))
        total = cur.fetchone()['total']
        cur.execute("SELECT SUM(prediction) AS pos FROM predictions WHERE user_id=%s",
                    (session['user_id'],))
        pos = cur.fetchone()['pos'] or 0
        cur.execute("""SELECT * FROM predictions WHERE user_id=%s
                       ORDER BY created_at DESC LIMIT 5""", (session['user_id'],))
        recent = cur.fetchall(); conn.close()
    except:
        total=0; pos=0; recent=[]

    return render_template('dashboard.html',
        total=total, positive=int(pos), negative=total-int(pos),
        recent=recent, best_model=best_name or 'N/A',
        model_results=model_results, plots=PLOT_LIST[:4])

@app.route('/predict', methods=['GET','POST'])
@login_required
def predict():
    if request.method == 'POST':
        try:
            age    = float(request.form['age'])
            gender = int(request.form['gender'])
            height = float(request.form['height'])
            weight = float(request.form['weight'])
            ap_hi  = int(request.form['ap_hi'])
            ap_lo  = int(request.form['ap_lo'])
            chol   = int(request.form['cholesterol'])
            gluc   = int(request.form['gluc'])
            smoke  = int(request.form['smoke'])
            alco   = int(request.form['alco'])
            active = int(request.form['active'])
            bmi    = round(weight / (height/100)**2, 1)

            chosen_model_name = request.form.get('model', best_name)
            chosen_model = all_models.get(chosen_model_name, best_model)

            input_data = np.array([[age, gender, height, weight,
                                    ap_hi, ap_lo, chol, gluc,
                                    smoke, alco, active, bmi]])
            scaled     = scaler.transform(input_data)
            pred       = int(chosen_model.predict(scaled)[0])
            prob       = float(chosen_model.predict_proba(scaled)[0][1])
            risk, color = risk_level(prob)

            # Save to MySQL
            try:
                conn = get_connection(); cur = conn.cursor()
                cur.execute("""INSERT INTO predictions
                    (user_id,age,gender,height,weight,ap_hi,ap_lo,
                     cholesterol,gluc,smoke,alco,active,bmi,
                     model_used,prediction,probability,risk_level)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (session['user_id'], age, gender, height, weight, ap_hi, ap_lo,
                     chol, gluc, smoke, alco, active, bmi,
                     chosen_model_name, pred, round(prob,4), risk))
                conn.close()
            except Exception as db_err:
                print(f'DB save error: {db_err}')

            return render_template('result.html',
                prediction=pred, probability=round(prob*100,1),
                risk=risk, color=color, bmi=bmi,
                model_used=chosen_model_name,
                inputs=dict(age=age,gender=gender,height=height,weight=weight,
                            ap_hi=ap_hi,ap_lo=ap_lo,cholesterol=chol,
                            gluc=gluc,smoke=smoke,alco=alco,active=active,bmi=bmi))
        except Exception as e:
            flash(f'Prediction error: {e}', 'danger')
    return render_template('predict.html',
                           models=list(all_models.keys()), best_model=best_name)

@app.route('/analytics')
@login_required
def analytics():
    return render_template('analytics.html',
                           plots=PLOT_LIST, model_results=model_results,
                           best_model=best_name)

@app.route('/history')
@login_required
def history():
    try:
        conn = get_connection(); cur = conn.cursor(dictionary=True)
        cur.execute("""SELECT * FROM predictions WHERE user_id=%s
                       ORDER BY created_at DESC""", (session['user_id'],))
        records = cur.fetchall(); conn.close()
    except:
        records = []
    return render_template('history.html', records=records)

@app.route('/api/stats')
@login_required
def api_stats():
    try:
        conn = get_connection(); cur = conn.cursor(dictionary=True)
        cur.execute("""SELECT DATE(created_at) as date,
                              SUM(prediction) as positive,
                              COUNT(*)-SUM(prediction) as negative
                       FROM predictions WHERE user_id=%s
                       GROUP BY DATE(created_at) ORDER BY date DESC LIMIT 30""",
                    (session['user_id'],))
        rows = cur.fetchall(); conn.close()
        for r in rows:
            if hasattr(r['date'],'isoformat'): r['date']=r['date'].isoformat()
        return jsonify(rows)
    except Exception as e:
        return jsonify({'error':str(e)})

if __name__ == '__main__':
    print('\n╔══════════════════════════════════════════╗')
    print('║  Cardiovascular Disease Prediction App  ║')
    print('╚══════════════════════════════════════════╝')
    try:
        init_db()
    except Exception as e:
        print(f'⚠  DB init error: {e}')
        print('   Check config.py for your MySQL credentials.')
    app.run(debug=True, host='0.0.0.0', port=5000)
