from flask import Flask, render_template, request, redirect, url_for, session, send_from_directory, jsonify
from flask_sqlalchemy import SQLAlchemy
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
import os
import fitz
import csv
import cv2
import base64
import numpy as np

app = Flask(__name__)
app.secret_key = "supersecretkey"

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['UPLOAD_FOLDER'] = 'uploads'
db = SQLAlchemy(app)

if not os.path.exists('uploads'):
    os.makedirs('uploads')

# =========================
# MODELS
# =========================

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True)
    password = db.Column(db.String(200))

class Candidate(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120))
    job_desc = db.Column(db.Text)
    resume = db.Column(db.String(200))
    score = db.Column(db.Float)
    status = db.Column(db.String(50))
    matched_skills = db.Column(db.Text)
    missing_skills = db.Column(db.Text)

    interview_score = db.Column(db.Float, default=0)
    final_score = db.Column(db.Float, default=0)

    face_flags = db.Column(db.Integer, default=0)
    face_status = db.Column(db.String(50), default="Not Started")

# =========================
# LOGIN REQUIRED
# =========================

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# =========================
# CREATE TABLES
# =========================

@app.before_request
def create_tables():
    db.create_all()
    if not User.query.filter_by(username="admin").first():
        admin = User(
            username="admin",
            password=generate_password_hash("admin123")
        )
        db.session.add(admin)
        db.session.commit()

# =========================
# LOGIN
# =========================

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        user = User.query.filter_by(username=username).first()

        if user and check_password_hash(user.password, password):
            session['user'] = user.username
            return redirect(url_for("dashboard"))
        else:
            return render_template("login.html", error="Invalid Credentials")

    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop('user', None)
    return redirect(url_for("login"))

# =========================
# PDF TEXT EXTRACTION
# =========================

def extract_text_from_pdf(filepath):
    text = ""
    doc = fitz.open(filepath)
    for page in doc:
        text += page.get_text()
    return text.lower()

# =========================
# UPLOAD + SCORING
# =========================

@app.route("/", methods=["GET", "POST"])
@app.route("/upload", methods=["GET", "POST"])
@login_required
def index():
    if request.method == "POST":
        email = request.form["email"]
        job_desc = request.form["job_desc"].lower()
        file = request.files["resume"]

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        resume_text = extract_text_from_pdf(filepath)

        skills = [
            "python", "flask", "sql", "machine learning",
            "react", "java", "data structures", "dbms",
            "cloud", "ai", "c++"
        ]

        matched = []
        missing = []

        for skill in skills:
            if skill in resume_text:
                matched.append(skill)
            else:
                missing.append(skill)

        score = round((len(matched) / len(skills)) * 100, 2)
        status = "Shortlisted" if score >= 60 else "Rejected"

        candidate = Candidate(
            email=email,
            job_desc=job_desc,
            resume=filename,
            score=score,
            status=status,
            matched_skills=",".join(matched),
            missing_skills=",".join(missing),
            final_score=score
        )

        db.session.add(candidate)
        db.session.commit()

        return redirect(url_for("dashboard"))

    return render_template("index.html")

# =========================
# DASHBOARD
# =========================

@app.route("/dashboard")
@login_required
def dashboard():
    candidates = Candidate.query.all()
    candidates = sorted(candidates, key=lambda x: x.final_score, reverse=True)

    for index, c in enumerate(candidates):
        c.rank = index + 1

    total = len(candidates)
    shortlisted = len([c for c in candidates if c.status == "Shortlisted"])
    rejected = len([c for c in candidates if c.status == "Rejected"])
    avg_score = round(sum([c.final_score for c in candidates]) / total, 2) if total > 0 else 0

    return render_template(
        "dashboard.html",
        candidates=candidates,
        total=total,
        shortlisted=shortlisted,
        rejected=rejected,
        avg_score=avg_score
    )

# =========================
# INTERVIEW
# =========================

@app.route("/interview/<int:id>", methods=["GET", "POST"])
@login_required
def interview(id):
    candidate = Candidate.query.get_or_404(id)

    if request.method == "POST":
        answers = [
            request.form.get("q1", ""),
            request.form.get("q2", ""),
            request.form.get("q3", ""),
            request.form.get("q4", ""),
            request.form.get("q5", "")
        ]

        score = sum([len(a.strip()) for a in answers])
        interview_score = round(min(score / 20, 100), 2)

        candidate.interview_score = interview_score
        candidate.final_score = round((candidate.score * 0.7) + (interview_score * 0.3), 2)

        db.session.commit()

        return redirect(url_for("dashboard"))

    return render_template("interview.html", candidate=candidate)

# =========================
# FACE MONITOR
# =========================

@app.route("/face_monitor/<int:id>", methods=["POST"])
@login_required
def face_monitor(id):
    candidate = Candidate.query.get_or_404(id)

    image_data = request.json['image']
    header, encoded = image_data.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) != 1:
        candidate.face_flags += 1
        candidate.face_status = "Suspicious"
    else:
        candidate.face_status = "Normal"

    db.session.commit()

    return jsonify({"status": candidate.face_status})

# =========================
# CANDIDATE DETAIL
# =========================

@app.route("/candidate/<int:id>")
@login_required
def candidate_detail(id):
    candidate = Candidate.query.get_or_404(id)

    all_candidates = Candidate.query.order_by(Candidate.final_score.desc()).all()
    rank = next((i+1 for i, c in enumerate(all_candidates) if c.id == candidate.id), None)

    matched = candidate.matched_skills.split(",") if candidate.matched_skills else []
    missing = candidate.missing_skills.split(",") if candidate.missing_skills else []

    return render_template(
        "candidate_detail.html",
        candidate=candidate,
        rank=rank,
        matched=matched,
        missing=missing
    )

# =========================
# RESUME
# =========================

@app.route("/resume/<filename>")
@login_required
def view_resume(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route("/download/<int:id>")
@login_required
def download_resume(id):
    candidate = Candidate.query.get_or_404(id)
    return send_from_directory(app.config['UPLOAD_FOLDER'], candidate.resume, as_attachment=True)

# =========================

if __name__ == "__main__":
    app.run(debug=True)