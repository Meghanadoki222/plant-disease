import os
import json
import numpy as np
import smtplib
from email.message import EmailMessage

from flask import Flask, render_template, request, url_for
from werkzeug.utils import secure_filename

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from flask_sqlalchemy import SQLAlchemy

# ================= APP SETUP ================= #
app = Flask(__name__)
app.secret_key = "plantcare_secret"

# ================= BASE DIR ================= #
basedir = os.path.abspath(os.path.dirname(__file__))
print("Base directory:", basedir)

# ================= CONFIG ================= #
UPLOAD_FOLDER = os.path.join(basedir, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# Database config
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(basedir, "messages.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# ================= LOAD MODEL ================= #
try:
    model = load_model("plant_disease_model.h5")
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
except Exception as e:
    print("Model loading error:", e)
    model = None
    class_names = []

# ================= DATABASE MODEL ================= #
class ContactMessage(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(120), nullable=False)
    phone = db.Column(db.String(20), nullable=False)
    message = db.Column(db.Text, nullable=False)

# ================= HELPER FUNCTIONS ================= #
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def model_predict(img_path):
    img = image.load_img(img_path, target_size=(128, 128))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0) / 255.0

    preds = model.predict(img)[0]
    idx = np.argmax(preds)
    return class_names[idx], preds[idx] * 100

# ================= EMAIL FUNCTION ================= #
def send_email(name, email, phone, message):
    try:
        msg = EmailMessage()
        msg["Subject"] = "New Contact Message - PlantCare"
        msg["From"] = "sruthimarpu328@gmail.com"
        msg["To"] = "sruthimarpu328@gmail.com"
        msg["Reply-To"] = email

        msg.set_content(
            f"""
New Contact Message

Name  : {name}
Email : {email}
Phone : {phone}

Message:
{message}
"""
        )

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(
                "sruthimarpu328@gmail.com",
                "xirnilakchauhqvr"   # Gmail App Password (NO spaces)
            )
            server.send_message(msg)

        print("Email sent successfully")

    except Exception as e:
        print("Email error:", e)

# ================= ROUTES ================= #
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/detect", methods=["GET", "POST"])
def detect():
    if request.method == "POST":
        file = request.files.get("image")

        if not file or file.filename == "":
            return render_template("detect.html", error="No image selected")

        if not allowed_file(file.filename):
            return render_template("detect.html", error="Invalid file type")

        filename = secure_filename(file.filename)
        path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(path)

        label, confidence = model_predict(path)

        return render_template(
            "result.html",
            image_path=url_for("static", filename=f"uploads/{filename}"),
            class_label=label.replace("___", " - "),
            confidence=round(confidence, 2),
        )

    return render_template("detect.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact", methods=["GET", "POST"])
def contact():
    success = False

    if request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        phone = request.form.get("phone")
        message = request.form.get("message")

        print("FORM DATA:", name, email, phone, message)

        new_msg = ContactMessage(
            name=name,
            email=email,
            phone=phone,
            message=message
        )

        db.session.add(new_msg)
        db.session.commit()

        send_email(name, email, phone, message)
        success = True

    return render_template("contact.html", success=success)

# ================= MAIN ================= #
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        print("Database created / verified")

    app.run(debug=True)
