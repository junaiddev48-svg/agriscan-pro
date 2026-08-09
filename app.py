# app.py - Deployment-ready version
# Secrets come from environment variables (.env locally, dashboard env vars in production).
# Inference uses the lightweight TFLite model so the app fits small cloud instances.
from flask import Flask, render_template, request, jsonify, redirect, url_for
import numpy as np
import base64
from PIL import Image
import io
import os
import re
import html
import time
import smtplib
import ssl
import threading
from collections import defaultdict
from functools import wraps
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from itsdangerous import URLSafeTimedSerializer, SignatureExpired, BadSignature
from pymongo import MongoClient
from bson.objectid import ObjectId
import bcrypt
import cv2

# Load .env in local development (no-op if python-dotenv absent or .env missing)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

app = Flask(__name__)

# ============================================
# CONFIGURATION (from environment)
# ============================================
SECRET_KEY = os.environ.get('SECRET_KEY')
MONGO_URI = os.environ.get('MONGO_URI')
EMAIL_USER = os.environ.get('EMAIL_USER')
EMAIL_PASSWORD = os.environ.get('EMAIL_PASSWORD')
BASE_URL = os.environ.get('BASE_URL')  # e.g. https://yourapp.onrender.com (optional)

if not SECRET_KEY:
    raise RuntimeError("SECRET_KEY environment variable is required. Set it in .env or your host's dashboard.")
if not MONGO_URI:
    raise RuntimeError("MONGO_URI environment variable is required. Set it in .env or your host's dashboard.")

app.config['SECRET_KEY'] = SECRET_KEY
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB cap on request size (image uploads)

# Cookie hardening: SameSite=Lax mitigates basic CSRF; Secure is auto-enabled when
# running behind Render (or any host that sets RENDER) so it doesn't break local http testing.
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['SESSION_COOKIE_SECURE'] = bool(os.environ.get('RENDER') or (BASE_URL or '').startswith('https'))

USERNAME_RE = re.compile(r'^[A-Za-z0-9_-]{3,20}$')
EMAIL_RE = re.compile(r'^[^@\s]+@[^@\s]+\.[^@\s]+$')

# ============================================
# RATE LIMITING (in-memory, per IP - good enough for a single worker)
# ============================================
_rate_limit_hits = defaultdict(list)


def rate_limit(max_requests=5, window_seconds=60):
    """Basic per-IP rate limit for login/signup/etc. Not distributed - fine for
    a single gunicorn worker, would need Redis or similar if scaled to multiple."""
    def decorator(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            ip = request.headers.get('X-Forwarded-For', request.remote_addr)
            ip = (ip or 'unknown').split(',')[0].strip()
            key = f"{ip}:{f.__name__}"
            now = time.time()
            hits = [t for t in _rate_limit_hits[key] if now - t < window_seconds]
            if len(hits) >= max_requests:
                return jsonify({'success': False, 'error': 'Too many attempts. Please wait a minute and try again.'}), 429
            hits.append(now)
            _rate_limit_hits[key] = hits
            return f(*args, **kwargs)
        return wrapped
    return decorator

# ============================================
# MONGODB CONNECTION
# ============================================
users_collection = None
detections_collection = None
try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    db = client.agriscan_db
    users_collection = db.users
    detections_collection = db.detections
    client.admin.command('ping')
    users_collection.create_index("username", unique=True)
    users_collection.create_index("email", unique=True)
    detections_collection.create_index("user_id")
    print("MongoDB connected successfully")
except Exception as e:
    # Don't crash the whole app at boot; requests will surface DB errors.
    print(f"WARNING: MongoDB not available at startup: {e}")

# ============================================
# FLASK-LOGIN
# ============================================
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login_page'
login_manager.login_message = 'Please login to access this page'

serializer = URLSafeTimedSerializer(app.config['SECRET_KEY'])


class User(UserMixin):
    """Custom User class for MongoDB + Flask-Login"""
    def __init__(self, user_data):
        self.id = str(user_data['_id'])
        self.username = user_data['username']
        self.email = user_data['email']
        self.password_hash = user_data['password_hash']
        self.created_at = user_data.get('created_at', datetime.utcnow())

    def check_password(self, password):
        return bcrypt.checkpw(password.encode('utf-8'), self.password_hash)


@login_manager.user_loader
def load_user(user_id):
    try:
        user_data = users_collection.find_one({'_id': ObjectId(user_id)})
    except Exception:
        return None
    if user_data:
        return User(user_data)
    return None

# ============================================
# ASYNC EMAIL
# ============================================

def send_email_async(to_email, subject, message_body):
    """Send email in background - doesn't slow down response."""
    if not EMAIL_USER or not EMAIL_PASSWORD:
        print("WARNING: EMAIL_USER/EMAIL_PASSWORD not set - skipping email send")
        return False

    def send():
        try:
            for port in [465, 587]:
                try:
                    msg = MIMEMultipart()
                    msg['From'] = EMAIL_USER
                    msg['To'] = to_email
                    msg['Subject'] = subject
                    msg.attach(MIMEText(message_body, 'html'))
                    if port == 465:
                        context = ssl.create_default_context()
                        with smtplib.SMTP_SSL("smtp.gmail.com", port, context=context) as server:
                            server.login(EMAIL_USER, EMAIL_PASSWORD)
                            server.sendmail(EMAIL_USER, to_email, msg.as_string())
                    else:
                        with smtplib.SMTP("smtp.gmail.com", port) as server:
                            server.starttls()
                            server.login(EMAIL_USER, EMAIL_PASSWORD)
                            server.sendmail(EMAIL_USER, to_email, msg.as_string())
                    print(f"Email sent to {to_email}")
                    return True
                except Exception as e:
                    print(f"Port {port} failed: {e}")
                    continue
            return False
        except Exception as e:
            print(f"Email error: {e}")
            return False

    thread = threading.Thread(target=send)
    thread.daemon = True
    thread.start()
    return True

# ============================================
# IMAGE VALIDATION
# ============================================

def is_human_face(image):
    """Check if image contains a human face"""
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        return len(faces) > 0
    except Exception:
        return False


def is_plant_image(image):
    """Check if image looks like a plant leaf (green foliage OR yellow/brown/tan
    diseased & senescent foliage - many blights, rusts and scabs leave little
    green behind, so a green-only check rejects genuinely diseased leaf photos).
    The brownish band tolerates low saturation and bright (washed-out) orange
    rust spots, and the 6% threshold still lets the haarcascade/dirt checks do
    their job while accepting heavily diseased leaves."""
    try:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, np.array([30, 30, 30]), np.array([90, 255, 255]))
        brownish_mask = cv2.inRange(hsv, np.array([5, 15, 20]), np.array([45, 255, 255]))
        leaf_mask = cv2.bitwise_or(green_mask, brownish_mask)
        leaf_percentage = np.sum(leaf_mask > 0) / (image.shape[0] * image.shape[1])
        return leaf_percentage > 0.06  # At least 6% leaf-colored (green or diseased tones)
    except Exception:
        return True  # If can't analyze, assume it's a plant


def validate_image(image):
    """Validate image - returns (is_valid, error_message)"""
    if is_human_face(image):
        return False, "Human face detected! Please upload a photo of a PLANT LEAF with disease symptoms."
    if not is_plant_image(image):
        return False, "No plant leaf detected! Please upload a clear photo of a plant leaf. Make sure the leaf is visible and well-lit."
    return True, "Valid plant image"


def preprocess_image(image_bytes):
    """Preprocess image for model prediction - works with any resolution."""
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32) / 255.0  # 'rescale' preprocessing, matches model.tflite
    return np.expand_dims(img_array, axis=0)

# ============================================
# MODEL (TFLite - small memory footprint)
# ============================================

def _load_interpreter(model_path):
    try:
        from ai_edge_litert.interpreter import Interpreter  # lightweight TFLite runtime (preferred)
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter  # legacy runtime name
        except ImportError:
            from tensorflow.lite import Interpreter  # falls back to full TF if installed
    return Interpreter(model_path=model_path)


MODEL_PATH = os.environ.get('MODEL_PATH', 'model.tflite')
interpreter = _load_interpreter(MODEL_PATH)
interpreter.allocate_tensors()
_input_details = interpreter.get_input_details()
_output_details = interpreter.get_output_details()
_predict_lock = threading.Lock()  # TFLite interpreter is not thread-safe


def predict(processed_img):
    """Run inference, returns 1-D probability array."""
    with _predict_lock:
        interpreter.set_tensor(_input_details[0]['index'], processed_img.astype(np.float32))
        interpreter.invoke()
        output = interpreter.get_tensor(_output_details[0]['index'])
    return output[0]


# Load class names
with open('class_names.txt', 'r') as f:
    classes = [line.strip() for line in f.readlines() if line.strip()]

print(f"Loaded {len(classes)} disease classes")

# ============================================
# AUTHENTICATION ROUTES
# ============================================

@app.route('/')
def index():
    if current_user.is_authenticated:
        return render_template('index.html')
    return render_template('login.html')


@app.route('/login-page')
def login_page():
    return render_template('login.html')


@app.route('/signup', methods=['POST'])
@rate_limit(max_requests=5, window_seconds=60)
def signup():
    data = request.get_json(silent=True) or {}
    username = (data.get('username') or '').strip()
    email = (data.get('email') or '').strip().lower()
    password = data.get('password') or ''

    if not username or not email or not password:
        return jsonify({'success': False, 'error': 'All fields required'})

    if not USERNAME_RE.match(username):
        return jsonify({'success': False, 'error': 'Username must be 3-20 characters: letters, numbers, underscore or hyphen only'})

    if not EMAIL_RE.match(email):
        return jsonify({'success': False, 'error': 'Please enter a valid email address'})

    if len(password) < 6:
        return jsonify({'success': False, 'error': 'Password must be at least 6 characters'})

    if users_collection.find_one({'username': username}):
        return jsonify({'success': False, 'error': 'Username already exists'})

    if users_collection.find_one({'email': email}):
        return jsonify({'success': False, 'error': 'Email already registered'})

    hashed_password = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())

    user = {
        'username': username,
        'email': email,
        'password_hash': hashed_password,
        'created_at': datetime.utcnow()
    }
    users_collection.insert_one(user)

    welcome_html = f"""
    <html>
    <body style="font-family: Arial, sans-serif; text-align: center;">
        <h2 style="color: #4CAF50;">Welcome to Agri Scan Pro!</h2>
        <p>Dear {username},</p>
        <p>Thank you for joining! You can now detect plant diseases using AI.</p>
        <p>Best regards,<br>Agri Scan Pro Team</p>
    </body>
    </html>
    """
    send_email_async(email, "Welcome to Agri Scan Pro!", welcome_html)

    return jsonify({'success': True, 'message': 'Account created! Please login.'})


@app.route('/login', methods=['POST'])
@rate_limit(max_requests=8, window_seconds=60)
def login():
    data = request.get_json(silent=True) or {}
    login_input = (data.get('username') or '').strip()
    password = data.get('password') or ''

    if not login_input or not password:
        return jsonify({'success': False, 'error': 'Username/email and password are required'})

    if '@' in login_input:
        user_data = users_collection.find_one({'email': login_input.lower()})
    else:
        user_data = users_collection.find_one({'username': login_input})

    if user_data and bcrypt.checkpw(password.encode('utf-8'), user_data['password_hash']):
        user = User(user_data)
        login_user(user)
        return jsonify({'success': True, 'redirect': '/'})
    return jsonify({'success': False, 'error': 'Invalid username/email or password'})


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login_page'))


@app.route('/forgot-password', methods=['POST'])
@rate_limit(max_requests=3, window_seconds=300)
def forgot_password():
    data = request.get_json(silent=True) or {}
    email = (data.get('email') or '').strip().lower()

    if not email:
        return jsonify({'success': False, 'error': 'Email is required'})

    user_data = users_collection.find_one({'email': email})
    if user_data:
        token = serializer.dumps(email, salt='password-reset')
        base_url = BASE_URL or request.host_url.rstrip('/')
        reset_link = f"{base_url}/reset-password/{token}"

        reset_html = f"""
        <html>
        <body style="font-family: Arial, sans-serif; text-align: center;">
            <h2 style="color: #ff9800;">Reset Your Password</h2>
            <p>Dear {user_data['username']},</p>
            <p>Click the link below to reset your password (valid for 1 hour):</p>
            <p><a href="{reset_link}" style="background: #ff9800; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px;">Reset Password</a></p>
            <p>If you didn't request this, please ignore this email.</p>
        </body>
        </html>
        """
        send_email_async(email, "Password Reset Request", reset_html)

    # Same response whether or not the email exists (prevents account enumeration)
    return jsonify({'success': True, 'message': 'If that email is registered, a reset link has been sent.'})


@app.route('/reset-password/<token>', methods=['GET', 'POST'])
def reset_password(token):
    try:
        email = serializer.loads(token, salt='password-reset', max_age=3600)
    except (SignatureExpired, BadSignature):
        return "<h2>Invalid or expired token. Please request a new password reset.</h2><a href='/login-page'>Back to Login</a>"

    if request.method == 'POST':
        data = request.get_json(silent=True) or {}
        new_password = data.get('password') or ''

        if len(new_password) < 6:
            return jsonify({'success': False, 'error': 'Password must be at least 6 characters'})

        hashed_password = bcrypt.hashpw(new_password.encode('utf-8'), bcrypt.gensalt())
        users_collection.update_one(
            {'email': email},
            {'$set': {'password_hash': hashed_password}}
        )
        return jsonify({'success': True, 'message': 'Password reset successfully!'})

    return render_template('reset_password.html', token=token)


@app.route('/user-info')
@login_required
def user_info():
    return jsonify({
        'username': current_user.username,
        'email': current_user.email,
        'detections_count': detections_collection.count_documents({'user_id': current_user.id})
    })


@app.route('/user-history')
@login_required
def user_history():
    user_detections = detections_collection.find({'user_id': current_user.id}).sort('created_at', -1)
    detections_list = []
    for d in user_detections:
        detections_list.append({
            'plant': d.get('plant_name', ''),
            'disease': d.get('disease_name', ''),
            'confidence': d.get('confidence', 0),
            'date': d.get('created_at', datetime.utcnow()).strftime('%Y-%m-%d %H:%M:%S')
        })
    return jsonify({'detections': detections_list})

# ============================================
# TREATMENTS DATABASE
# ============================================

# Keyed EXACTLY to the strings in class_names.txt (the model's real output labels).
# Covers all 38 classes the model can predict.
TREATMENTS = {
    'Apple___Apple_scab': {
        'plant': 'Apple',
        'disease_name': 'Apple Scab',
        'symptoms': 'Olive-green to black velvety spots on leaves and fruit.',
        'chemical': 'Apply Captan 50 WP (2g/L) OR Myclobutanil (1.5ml/L) every 7-10 days.',
        'organic': 'Spray sulfur solution (30g/L) weekly. Apply neem oil (5ml/L).',
        'prevention': '- Plant resistant varieties\n- Prune for air circulation\n- Rake fallen leaves in autumn',
        'action': 'URGENT: Apply fungicide immediately. Remove infected leaves.'
    },
    'Apple___Black_rot': {
        'plant': 'Apple',
        'disease_name': 'Black Rot',
        'symptoms': 'Purple-bordered circular leaf spots ("frog-eye"); rotting, mummified fruit.',
        'chemical': 'Apply Captan or Thiophanate-methyl per label from bloom through summer.',
        'organic': 'Prune out cankers and dead wood; remove mummified fruit; sulfur or copper sprays.',
        'prevention': '- Prune out dead/diseased wood in winter\n- Remove mummified fruit and cankers\n- Improve air circulation',
        'action': 'Remove infected fruit and cankers promptly; apply fungicide starting at bloom.'
    },
    'Apple___Cedar_apple_rust': {
        'plant': 'Apple',
        'disease_name': 'Cedar Apple Rust',
        'symptoms': 'Bright orange-yellow spots on leaves; needs nearby juniper/cedar host to complete its cycle.',
        'chemical': 'Apply Myclobutanil or Propiconazole starting at pink bud stage, every 7-10 days.',
        'organic': 'Sulfur sprays at early symptom onset; remove nearby galls on junipers if possible.',
        'prevention': '- Plant resistant apple varieties\n- Remove nearby juniper/cedar trees if feasible\n- Avoid planting near red cedar',
        'action': 'Apply fungicide at first sign of orange spots; remove severely infected leaves.'
    },
    'Apple___healthy': {
        'plant': 'Apple',
        'disease_name': 'Healthy Apple Tree',
        'symptoms': 'No visible symptoms. Healthy green leaves.',
        'chemical': 'No treatment needed.',
        'organic': 'Maintain good orchard hygiene.',
        'prevention': '- Regular monitoring weekly\n- Balanced fertilizer\n- Proper pruning',
        'action': 'Continue regular care. Monitor weekly.'
    },
    'Blueberry___healthy': {
        'plant': 'Blueberry',
        'disease_name': 'Healthy Blueberry Plant',
        'symptoms': 'No visible symptoms. Vigorous green foliage.',
        'chemical': 'No treatment needed.',
        'organic': 'Maintain acidic, well-drained soil and mulch.',
        'prevention': '- Test and maintain soil pH 4.5-5.5\n- Prune annually for airflow\n- Regular monitoring',
        'action': 'Continue regular care.'
    },
    'Cherry_(including_sour)___Powdery_mildew': {
        'plant': 'Cherry',
        'disease_name': 'Powdery Mildew',
        'symptoms': 'White powdery coating on leaves and shoots; leaves may curl or twist.',
        'chemical': 'Apply sulfur or Myclobutanil fungicide at first sign, repeat every 7-14 days.',
        'organic': 'Spray neem oil (5ml/L) or a milk solution (1:9 with water) weekly.',
        'prevention': '- Prune for good air circulation\n- Avoid excess nitrogen fertilizer\n- Plant resistant varieties',
        'action': 'Apply fungicide at first sign of white coating; prune affected shoots.'
    },
    'Cherry_(including_sour)___healthy': {
        'plant': 'Cherry',
        'disease_name': 'Healthy Cherry Tree',
        'symptoms': 'No visible symptoms. Healthy green leaves.',
        'chemical': 'No treatment needed.',
        'organic': 'Maintain good orchard hygiene.',
        'prevention': '- Regular monitoring\n- Balanced fertilizer\n- Proper pruning for airflow',
        'action': 'Continue regular care.'
    },
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': {
        'plant': 'Corn/Maize',
        'disease_name': 'Gray Leaf Spot (Cercospora)',
        'symptoms': 'Rectangular tan-to-gray lesions running parallel to leaf veins.',
        'chemical': 'Apply a strobilurin or triazole fungicide (e.g. Azoxystrobin, Propiconazole) at early symptom onset.',
        'organic': 'Neem oil sprays weekly; improve airflow between plants.',
        'prevention': '- Rotate away from corn for 1-2 years\n- Plant resistant hybrids\n- Till under crop residue',
        'action': 'Apply fungicide if lesions spread past lower leaves before tasseling.'
    },
    'Corn_(maize)___Common_rust_': {
        'plant': 'Corn/Maize',
        'disease_name': 'Common Rust',
        'symptoms': 'Small oval reddish-brown pustules on both leaf surfaces.',
        'chemical': 'Apply Azoxystrobin (1ml/L) OR Propiconazole (1ml/L) if severe.',
        'organic': 'Neem oil (5ml/L) weekly at early symptoms.',
        'prevention': '- Plant resistant hybrids\n- Early planting\n- Balanced nitrogen',
        'action': 'Apply fungicide within 5 days of first symptoms if infection is heavy.'
    },
    'Corn_(maize)___Northern_Leaf_Blight': {
        'plant': 'Corn/Maize',
        'disease_name': 'Northern Leaf Blight',
        'symptoms': 'Long, cigar-shaped gray-green to tan lesions on leaves.',
        'chemical': 'Apply a strobilurin/triazole fungicide at first symptoms, especially before tasseling.',
        'organic': 'Neem oil sprays; remove severely infected lower leaves.',
        'prevention': '- Plant resistant hybrids\n- Rotate crops\n- Till under residue after harvest',
        'action': 'Apply fungicide promptly if lesions appear on upper leaves before/at tasseling.'
    },
    'Corn_(maize)___healthy': {
        'plant': 'Corn/Maize',
        'disease_name': 'Healthy Corn Plant',
        'symptoms': 'Green healthy leaves, strong stalks.',
        'chemical': 'No treatment needed.',
        'organic': 'Continue good practices.',
        'prevention': '- Regular field scouting\n- Balanced NPK fertilization',
        'action': 'Continue regular care.'
    },
    'Grape___Black_rot': {
        'plant': 'Grape',
        'disease_name': 'Black Rot',
        'symptoms': 'Brown circular spots on leaves. Black shriveled grapes.',
        'chemical': 'Apply Myclobutanil (1.5ml/L) OR Captan (2g/L).',
        'organic': 'Spray sulfur solution (30g/L) weekly. Remove mummified grapes.',
        'prevention': '- Prune for air circulation\n- Remove mummified grapes',
        'action': 'Remove infected grapes immediately.'
    },
    'Grape___Esca_(Black_Measles)': {
        'plant': 'Grape',
        'disease_name': 'Esca (Black Measles)',
        'symptoms': 'Tiger-stripe pattern of dark red/yellow streaks between leaf veins; dark spots on berries.',
        'chemical': 'No fully effective chemical cure; fungicide trunk applications and wound sealants can slow spread - consult a viticulture specialist.',
        'organic': 'Remove and destroy infected wood; disinfect pruning tools between cuts.',
        'prevention': '- Avoid pruning during wet weather\n- Disinfect tools between plants\n- Remove severely infected vines',
        'action': 'Prune out and destroy affected wood; disinfect tools; monitor vine closely.'
    },
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': {
        'plant': 'Grape',
        'disease_name': 'Leaf Blight (Isariopsis Leaf Spot)',
        'symptoms': 'Angular reddish-brown spots on leaves that may merge and cause defoliation.',
        'chemical': 'Apply copper-based or Mancozeb fungicide every 10-14 days during wet periods.',
        'organic': 'Spray copper soap or sulfur; remove fallen infected leaves.',
        'prevention': '- Improve canopy air circulation\n- Remove and destroy fallen leaves\n- Avoid overhead irrigation',
        'action': 'Apply fungicide at first sign of spots; remove heavily infected leaves.'
    },
    'Grape___healthy': {
        'plant': 'Grape',
        'disease_name': 'Healthy Grape Vine',
        'symptoms': 'No visible symptoms. Healthy green leaves.',
        'chemical': 'No treatment needed.',
        'organic': 'Maintain good vineyard hygiene.',
        'prevention': '- Regular monitoring\n- Proper pruning for airflow\n- Balanced fertilization',
        'action': 'Continue regular care.'
    },
    'Orange___Haunglongbing_(Citrus_greening)': {
        'plant': 'Orange/Citrus',
        'disease_name': 'Huanglongbing (Citrus Greening)',
        'symptoms': 'Blotchy yellow mottling on leaves (asymmetric across midrib), lopsided bitter fruit, twig dieback.',
        'chemical': 'No cure exists. Control the Asian citrus psyllid vector with recommended insecticides to slow spread.',
        'organic': 'Remove and destroy infected trees to prevent spread; control psyllid populations.',
        'prevention': '- Use certified disease-free nursery stock\n- Control psyllid vectors\n- Remove infected trees promptly',
        'action': 'CRITICAL: Report to local agricultural authority. Remove infected tree to protect nearby citrus.'
    },
    'Peach___Bacterial_spot': {
        'plant': 'Peach',
        'disease_name': 'Bacterial Spot',
        'symptoms': 'Small dark angular spots on leaves that may fall out leaving "shot holes"; pitted fruit lesions.',
        'chemical': 'Apply copper-based bactericide during dormant season and early season per label.',
        'organic': 'Copper soap sprays at bud break; avoid overhead irrigation.',
        'prevention': '- Plant resistant varieties\n- Avoid overhead watering\n- Prune for airflow',
        'action': 'Apply copper spray early in the season; remove severely infected shoots.'
    },
    'Peach___healthy': {
        'plant': 'Peach',
        'disease_name': 'Healthy Peach Tree',
        'symptoms': 'No visible symptoms. Healthy green leaves.',
        'chemical': 'No treatment needed.',
        'organic': 'Maintain good orchard hygiene.',
        'prevention': '- Regular monitoring\n- Balanced fertilizer\n- Proper pruning',
        'action': 'Continue regular care.'
    },
    'Pepper,_bell___Bacterial_spot': {
        'plant': 'Bell Pepper',
        'disease_name': 'Bacterial Spot',
        'symptoms': 'Small water-soaked spots on leaves turning dark brown with yellow halos; scabby fruit lesions.',
        'chemical': 'Apply copper hydroxide + Mancozeb weekly, starting at first symptoms.',
        'organic': 'Copper soap spray; remove infected plant debris.',
        'prevention': '- Use disease-free seed/transplants\n- Avoid overhead watering\n- Rotate crops 2-3 years',
        'action': 'Apply copper spray promptly; remove and destroy infected plants if severe.'
    },
    'Pepper,_bell___healthy': {
        'plant': 'Bell Pepper',
        'disease_name': 'Healthy Bell Pepper Plant',
        'symptoms': 'No visible symptoms. Healthy green leaves.',
        'chemical': 'No treatment needed.',
        'organic': 'Continue good garden practices.',
        'prevention': '- Regular monitoring\n- Balanced fertilization\n- Crop rotation',
        'action': 'Continue regular care.'
    },
    'Potato___Early_blight': {
        'plant': 'Potato',
        'disease_name': 'Early Blight',
        'symptoms': 'Dark brown spots with concentric "target" rings, usually starting on older/lower leaves.',
        'chemical': 'Apply Chlorothalonil or Mancozeb every 7-10 days once symptoms appear.',
        'organic': 'Copper-based spray weekly; remove infected lower leaves.',
        'prevention': '- Crop rotation (3+ years)\n- Balanced fertilization, avoid plant stress\n- Use certified seed potatoes',
        'action': 'Apply fungicide at first spots; remove and destroy infected foliage.'
    },
    'Potato___Late_blight': {
        'plant': 'Potato',
        'disease_name': 'Late Blight',
        'symptoms': 'Dark brown/black lesions on leaves with white fuzzy growth.',
        'chemical': 'Apply Mancozeb (2g/L) + Cymoxanil (0.5g/L) immediately!',
        'organic': 'Apply copper hydroxide (2g/L) urgently. Remove infected plants.',
        'prevention': '- Use certified seed potatoes\n- Plant resistant varieties',
        'action': 'EXTREME URGENCY! Spray immediately!'
    },
    'Potato___healthy': {
        'plant': 'Potato',
        'disease_name': 'Healthy Potato Plant',
        'symptoms': 'Green healthy leaves, vigorous growth.',
        'chemical': 'No treatment needed.',
        'organic': 'Continue good agricultural practices.',
        'prevention': '- Use certified seed potatoes\n- Crop rotation',
        'action': 'Continue regular care.'
    },
    'Raspberry___healthy': {
        'plant': 'Raspberry',
        'disease_name': 'Healthy Raspberry Plant',
        'symptoms': 'No visible symptoms. Healthy green canes and leaves.',
        'chemical': 'No treatment needed.',
        'organic': 'Maintain good cane hygiene and airflow.',
        'prevention': '- Prune out old canes after fruiting\n- Regular monitoring\n- Avoid overcrowding',
        'action': 'Continue regular care.'
    },
    'Soybean___healthy': {
        'plant': 'Soybean',
        'disease_name': 'Healthy Soybean Plant',
        'symptoms': 'No visible symptoms. Healthy green leaves.',
        'chemical': 'No treatment needed.',
        'organic': 'Continue good field practices.',
        'prevention': '- Crop rotation\n- Balanced fertilization\n- Regular field scouting',
        'action': 'Continue regular care.'
    },
    'Squash___Powdery_mildew': {
        'plant': 'Squash',
        'disease_name': 'Powdery Mildew',
        'symptoms': 'White powdery patches on leaves and stems, often starting on upper leaf surface.',
        'chemical': 'Apply sulfur or potassium bicarbonate fungicide at first sign, every 7-14 days.',
        'organic': 'Spray neem oil (5ml/L) or milk solution (1:9 with water) weekly.',
        'prevention': '- Plant resistant varieties\n- Space plants for airflow\n- Avoid overhead watering',
        'action': 'Apply fungicide at first white patches; remove severely affected leaves.'
    },
    'Strawberry___Leaf_scorch': {
        'plant': 'Strawberry',
        'disease_name': 'Leaf Scorch',
        'symptoms': 'Purple to brown spots between leaf veins.',
        'chemical': 'Apply Captan (2g/L) OR Myclobutanil (1.5ml/L).',
        'organic': 'Spray compost tea weekly. Apply neem oil (5ml/L).',
        'prevention': '- Plant resistant varieties\n- Remove old leaves',
        'action': 'Apply fungicide immediately.'
    },
    'Strawberry___healthy': {
        'plant': 'Strawberry',
        'disease_name': 'Healthy Strawberry Plant',
        'symptoms': 'No visible symptoms. Healthy green leaves.',
        'chemical': 'No treatment needed.',
        'organic': 'Continue good garden hygiene.',
        'prevention': '- Regular monitoring\n- Remove old/dead leaves\n- Proper spacing for airflow',
        'action': 'Continue regular care.'
    },
    'Tomato___Bacterial_spot': {
        'plant': 'Tomato',
        'disease_name': 'Bacterial Spot',
        'symptoms': 'Small dark spots with yellow halos on leaves.',
        'chemical': 'Apply Copper hydroxide (2g/L) + Mancozeb (2g/L) weekly.',
        'organic': 'Apply copper soap (1.5g/L). Remove infected plants.',
        'prevention': '- Use disease-free seeds\n- Avoid overhead watering',
        'action': 'Apply copper spray immediately.'
    },
    'Tomato___Early_blight': {
        'plant': 'Tomato',
        'disease_name': 'Early Blight',
        'symptoms': 'Dark brown spots with concentric "target" rings, typically on lower/older leaves first.',
        'chemical': 'Apply Chlorothalonil or Mancozeb every 7-10 days once symptoms appear.',
        'organic': 'Copper-based spray weekly; remove and destroy infected lower leaves.',
        'prevention': '- Crop rotation (3+ years)\n- Stake plants and mulch to reduce soil splash\n- Avoid overhead watering',
        'action': 'Apply fungicide at first spots; remove infected foliage.'
    },
    'Tomato___Late_blight': {
        'plant': 'Tomato',
        'disease_name': 'Late Blight',
        'symptoms': 'Water-soaked gray-green lesions turning brown/black, white fuzzy growth in humid conditions.',
        'chemical': 'Apply Mancozeb + Cymoxanil OR Chlorothalonil immediately; this disease spreads fast.',
        'organic': 'Apply copper hydroxide urgently. Remove and destroy infected plants.',
        'prevention': '- Use resistant varieties\n- Avoid overhead watering\n- Provide good air circulation',
        'action': 'EXTREME URGENCY! Spray immediately and remove infected plants to stop spread.'
    },
    'Tomato___Leaf_Mold': {
        'plant': 'Tomato',
        'disease_name': 'Leaf Mold',
        'symptoms': 'Pale yellow spots on upper leaf surface, olive-green to gray mold on the underside.',
        'chemical': 'Apply Chlorothalonil or Mancozeb at first symptoms, especially in humid/greenhouse conditions.',
        'organic': 'Improve ventilation; copper-based spray; remove infected leaves.',
        'prevention': '- Increase spacing and ventilation (common in greenhouses)\n- Avoid overhead watering\n- Use resistant varieties',
        'action': 'Improve airflow immediately; apply fungicide if spreading.'
    },
    'Tomato___Septoria_leaf_spot': {
        'plant': 'Tomato',
        'disease_name': 'Septoria Leaf Spot',
        'symptoms': 'Small circular spots with dark borders and gray/tan centers, tiny black specks in the center.',
        'chemical': 'Apply Chlorothalonil or Mancozeb every 7-10 days once symptoms appear.',
        'organic': 'Copper-based spray; remove and destroy infected lower leaves.',
        'prevention': '- Rotate crops\n- Mulch to reduce soil splash onto leaves\n- Avoid overhead watering',
        'action': 'Apply fungicide promptly; remove heavily spotted leaves.'
    },
    'Tomato___Spider_mites Two-spotted_spider_mite': {
        'plant': 'Tomato',
        'disease_name': 'Two-Spotted Spider Mite Infestation',
        'symptoms': 'Fine yellow stippling on leaves, fine webbing, leaves may bronze and dry out in heavy infestations.',
        'chemical': 'Apply a miticide (e.g. abamectin) if infestation is severe; rotate products to avoid resistance.',
        'organic': 'Spray insecticidal soap or neem oil, covering leaf undersides; increase humidity around plants.',
        'prevention': '- Avoid excess dust/dry conditions\n- Regularly hose down foliage\n- Encourage predatory mites/beneficial insects',
        'action': 'Treat promptly - mite populations grow fast in hot, dry weather.'
    },
    'Tomato___Target_Spot': {
        'plant': 'Tomato',
        'disease_name': 'Target Spot',
        'symptoms': 'Brown lesions with concentric rings (target-like pattern) on leaves, stems and fruit.',
        'chemical': 'Apply Chlorothalonil or Azoxystrobin at first symptoms, repeat per label interval.',
        'organic': 'Copper-based spray; remove infected leaves and improve airflow.',
        'prevention': '- Rotate crops\n- Avoid overhead watering\n- Stake/prune for better airflow',
        'action': 'Apply fungicide promptly; remove heavily infected foliage.'
    },
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': {
        'plant': 'Tomato',
        'disease_name': 'Tomato Yellow Leaf Curl Virus',
        'symptoms': 'Upward leaf curling, yellowing leaf margins, stunted growth; spread by whiteflies.',
        'chemical': 'No chemical cure. Control whitefly vector with recommended insecticides or insecticidal soap.',
        'organic': 'Use reflective mulch and yellow sticky traps to reduce whiteflies; remove infected plants.',
        'prevention': '- Use virus-resistant varieties\n- Control whiteflies with row covers/traps\n- Remove and destroy infected plants promptly',
        'action': 'Remove infected plants to prevent spread; control whitefly population.'
    },
    'Tomato___Tomato_mosaic_virus': {
        'plant': 'Tomato',
        'disease_name': 'Tomato Mosaic Virus',
        'symptoms': 'Mottled light/dark green mosaic pattern on leaves, leaf distortion, stunted growth.',
        'chemical': 'No chemical cure. Focus on sanitation and preventing spread.',
        'organic': 'Remove and destroy infected plants; disinfect tools and hands (virus spreads by contact).',
        'prevention': '- Use certified virus-free seed\n- Wash hands/disinfect tools between plants\n- Avoid tobacco use near plants (can carry related virus)',
        'action': 'Remove infected plants immediately; disinfect tools to prevent spreading to healthy plants.'
    },
    'Tomato___healthy': {
        'plant': 'Tomato',
        'disease_name': 'Healthy Tomato Plant',
        'symptoms': 'No visible symptoms. Healthy green leaves.',
        'chemical': 'No treatment needed.',
        'organic': 'Continue good garden practices.',
        'prevention': '- Regular monitoring\n- Balanced fertilization\n- Proper spacing and staking',
        'action': 'Continue regular care.'
    }
}


def get_detailed_treatment(class_name):
    """Look up treatment info for a predicted class. Tries an exact match first
    (this is how the 38 real model classes are keyed), then falls back to a
    fuzzy substring match, then a generic response as a last resort."""
    if class_name in TREATMENTS:
        return TREATMENTS[class_name]

    for key in TREATMENTS:
        if key.lower() == class_name.lower():
            return TREATMENTS[key]

    for key in TREATMENTS:
        if key.lower() in class_name.lower() or class_name.lower() in key.lower():
            return TREATMENTS[key]

    plant_name = class_name.split('___')[0] if '___' in class_name else class_name
    return {
        'plant': plant_name,
        'disease_name': class_name.replace('_', ' ').replace('___', ' - '),
        'symptoms': 'Visible disease symptoms on leaves or fruit.',
        'chemical': 'Consult local agricultural extension service.',
        'organic': 'Remove infected plant parts. Maintain good garden hygiene.',
        'prevention': '- Crop rotation (3-4 years)\n- Use disease-free seeds/plants',
        'action': 'Monitor closely. Apply appropriate treatment locally.'
    }

# ============================================
# DETECTION
# ============================================

@app.route('/detect', methods=['POST'])
@login_required
def detect():
    try:
        data = request.get_json(silent=True) or {}
        image_field = data.get('image') or ''
        if ',' not in image_field:
            return jsonify({'success': False, 'error': 'No image received. Please upload a photo of a plant leaf.'})

        image_data = image_field.split(',')[1]
        image_bytes = base64.b64decode(image_data)

        # Convert to OpenCV image for validation
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({'success': False, 'error': 'Could not read the image. Please upload a valid JPG or PNG photo.'})

        # Validate: reject faces / non-plant photos
        is_valid, error_message = validate_image(img)
        if not is_valid:
            return jsonify({'success': False, 'error': error_message})

        # Predict
        processed_img = preprocess_image(image_bytes)
        predictions = predict(processed_img)
        predicted_idx = int(np.argmax(predictions))
        predicted_class = classes[predicted_idx]
        confidence = float(predictions[predicted_idx] * 100)

        treatment = get_detailed_treatment(predicted_class)

        # Save detection to MongoDB
        detection = {
            'user_id': current_user.id,
            'plant_name': treatment['plant'],
            'disease_name': treatment['disease_name'],
            'confidence': confidence,
            'symptoms': treatment['symptoms'],
            'chemical_treatment': treatment['chemical'],
            'organic_treatment': treatment['organic'],
            'prevention': treatment['prevention'],
            'action': treatment['action'],
            'created_at': datetime.utcnow()
        }
        detections_collection.insert_one(detection)

        return jsonify({
            'success': True,
            'plant': treatment['plant'],
            'disease': treatment['disease_name'],
            'confidence': round(confidence, 1),
            'symptoms': treatment['symptoms'],
            'chemical_treatment': treatment['chemical'],
            'organic_treatment': treatment['organic'],
            'prevention': treatment['prevention'],
            'action': treatment['action']
        })

    except Exception as e:
        print(f"Detect error: {e}")
        return jsonify({'success': False, 'error': 'Something went wrong. Please try with a clearer image of a plant leaf.'})


@app.route('/send-message', methods=['POST'])
@rate_limit(max_requests=5, window_seconds=300)
def send_message():
    try:
        data = request.get_json(silent=True) or {}
        name = (data.get('name') or '').strip()
        email = (data.get('email') or '').strip()
        message = (data.get('message') or '').strip()

        if not name or not email or not message:
            return jsonify({'success': False, 'error': 'All fields are required'})

        # Escape before embedding in HTML email - these are untrusted, unrestricted
        # user text (unlike username/email which are validated at signup).
        safe_name = html.escape(name)
        safe_email = html.escape(email)
        safe_message = html.escape(message).replace('\n', '<br>')

        subject = f"New Message from {safe_name} - Agri Scan Pro"
        body = f"""
        <html>
        <body>
            <h2>New Contact Form Message</h2>
            <p><strong>Name:</strong> {safe_name}</p>
            <p><strong>Email:</strong> {safe_email}</p>
            <p><strong>Message:</strong></p>
            <p>{safe_message}</p>
        </body>
        </html>
        """
        send_email_async(EMAIL_USER, subject, body)

        reply_body = f"""
        <html>
        <body>
            <h2>Thank you for contacting Agri Scan Pro!</h2>
            <p>Dear {safe_name},</p>
            <p>We have received your message and will get back to you within 24-48 hours.</p>
            <p>Best regards,<br>Agri Scan Pro Team</p>
        </body>
        </html>
        """
        send_email_async(email, "Thank you for contacting Agri Scan Pro", reply_body)

        return jsonify({'success': True, 'message': 'Message sent successfully!'})
    except Exception as e:
        print(f"Send-message error: {e}")
        return jsonify({'success': False, 'error': 'Could not send message. Please try again later.'})


@app.route('/health')
def health():
    """Health check endpoint for uptime monitors / load balancers."""
    return jsonify({'status': 'ok', 'classes': len(classes)})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("=" * 60)
    print("AGRI SCAN PRO")
    print("=" * 60)
    print(f"Model loaded ({len(classes)} classes) | http://localhost:{port}")
    app.run(debug=False, host='0.0.0.0', port=port)
