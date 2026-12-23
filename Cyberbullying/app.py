import json
import logging
import os
import re
import secrets
import uuid
from pathlib import Path

import pandas as pd
from flask import Flask, flash, redirect, render_template, request, send_from_directory, session, url_for
from flask_wtf.csrf import CSRFProtect
from mysql.connector import Error as MySQLError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename
from waitress import serve

import database
from preprocessing import clean_text, detect_dataset_columns, prepare_dataset
from predict import predict_category
from test_model import run_testing
from train_model import run_training


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "dataset" / "cyberbullying_tweets.csv"
UPLOAD_DIR = BASE_DIR / "dataset" / "uploads"
MODEL_DIR = BASE_DIR / "models"
GRAPH_DIR = BASE_DIR / "graphs"

app = Flask(__name__)
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "50"))

app.config.update(
    SECRET_KEY=os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "0") == "1",
    MAX_CONTENT_LENGTH=MAX_UPLOAD_MB * 1024 * 1024,
)
CSRFProtect(app)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@app.errorhandler(RequestEntityTooLarge)
def handle_request_too_large(_exc):
    flash(f"The upload exceeds the {MAX_UPLOAD_MB} MB limit.", "danger")
    return redirect(url_for("upload"))


def _get_dataset_path():
    selected = session.get("dataset_path")
    if selected:
        path = Path(selected).resolve()
        if path.is_file() and UPLOAD_DIR.resolve() in path.parents:
            return path
    return DEFAULT_DATASET


def _read_dataset():
    path = _get_dataset_path()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    text_col, target_col = detect_dataset_columns(frame)
    return frame, text_col, target_col


def _database_error(exc):
    error_number = getattr(exc, "errno", None)
    logger.error("Database operation failed (MySQL error %s)", error_number, exc_info=exc)
    if error_number == 1045:
        message = (
            "MySQL rejected the configured login. Set the correct MYSQL_USER and "
            "MYSQL_PASSWORD in the project's .env file, then restart the app."
        )
    elif error_number == 1049:
        message = "The cyberbullying_db database does not exist. Execute schema.sql in MySQL Workbench."
    elif error_number == 1146:
        message = "An application table is missing. Execute schema.sql in MySQL Workbench."
    elif error_number == 2003:
        message = "Cannot reach MySQL. Check that the MySQL service is running and MYSQL_HOST/MYSQL_PORT are correct."
    else:
        message = f"MySQL request failed (error {error_number or 'unknown'}). Check the application log for details."
    flash(message, "danger")


def _performance():
    path = MODEL_DIR / "performance.json"
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            result = json.load(stream)
    else:
        result = {}
    training_path = MODEL_DIR / "training.json"
    if training_path.is_file():
        with training_path.open(encoding="utf-8") as stream:
            training_result = json.load(stream)
        for key in ("training_records", "testing_records", "total_records", "k", "model_type", "categories"):
            result.setdefault(key, training_result.get(key))
    return result


def login_required(view):
    from functools import wraps

    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to access the dashboard.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


@app.route("/")
def index():
    return redirect(url_for("dashboard") if "user_id" in session else url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")
        if not full_name or len(full_name) > 150 or not email or len(email) > 254:
            flash("Enter a valid name and email address.", "danger")
        elif not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email) or password != confirm or len(password) < 8 or len(password) > 128:
            flash("Use a valid email and matching password of 8–128 characters.", "danger")
        else:
            try:
                with database.get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute("SELECT id FROM users WHERE email = %s", (email,))
                    if cursor.fetchone():
                        flash("An account with that email already exists.", "warning")
                    else:
                        cursor.execute(
                            "INSERT INTO users (full_name, email, password_hash) VALUES (%s, %s, %s)",
                            (full_name, email, generate_password_hash(password)),
                        )
                        conn.commit()
                        flash("Registration successful. Please log in.", "success")
                        return redirect(url_for("login"))
            except MySQLError as exc:
                _database_error(exc)
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        try:
            with database.get_connection() as conn:
                cursor = conn.cursor(dictionary=True)
                cursor.execute("SELECT id, full_name, password_hash FROM users WHERE email = %s", (email,))
                user = cursor.fetchone()
            if user and check_password_hash(user["password_hash"], password):
                session.clear()
                session["user_id"] = user["id"]
                session["full_name"] = user["full_name"]
                return redirect(url_for("dashboard"))
            flash("Invalid email or password.", "danger")
        except MySQLError as exc:
            _database_error(exc)
    return render_template("login.html")


@app.post("/logout")
@login_required
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


@app.get("/dashboard")
@login_required
def dashboard():
    try:
        frame, _, target_col = _read_dataset()
        categories = frame[target_col].fillna("").astype(str).value_counts()
        dataset_count = len(frame)
        bullying_count = int(categories.drop(labels=["not_cyberbullying"], errors="ignore").sum())
        non_bullying = int(categories.get("not_cyberbullying", 0))
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        logger.warning("Unable to summarize dataset: %s", exc)
        dataset_count = bullying_count = non_bullying = 0
        categories = pd.Series(dtype="int64")

    try:
        with database.get_connection() as conn:
            cursor = conn.cursor(dictionary=True)
            cursor.execute("SELECT COUNT(*) AS count FROM prediction_history WHERE user_id = %s", (session["user_id"],))
            predictions = cursor.fetchone()["count"]
            cursor.execute("SELECT COUNT(*) AS count FROM dataset_uploads WHERE uploaded_by = %s", (session["user_id"],))
            uploads = cursor.fetchone()["count"]
    except MySQLError as exc:
        _database_error(exc)
        predictions = uploads = 0
    performance = _performance()
    return render_template(
        "dashboard.html",
        dataset_count=dataset_count,
        training_count=performance.get("training_records", 0),
        testing_count=performance.get("testing_records", 0),
        predictions=predictions,
        accuracy=performance.get("accuracy"),
        bullying_count=bullying_count,
        non_bullying=non_bullying,
        uploads=uploads,
        categories=categories.to_dict(),
    )


@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    if request.method == "POST":
        uploaded = request.files.get("dataset")
        if not uploaded or not uploaded.filename:
            flash("Choose a CSV file to upload.", "warning")
        elif Path(uploaded.filename).suffix.lower() != ".csv":
            flash("Only CSV files are supported.", "danger")
        else:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            filename = f"{uuid.uuid4().hex}_{secure_filename(uploaded.filename)}"
            path = UPLOAD_DIR / filename
            try:
                uploaded.save(path)
                frame = pd.read_csv(path, nrows=5)
                text_col, target_col = detect_dataset_columns(frame)
                full_frame = pd.read_csv(path)
                if full_frame.empty:
                    raise ValueError("The uploaded CSV has no records.")
                if full_frame[text_col].isna().all() or full_frame[target_col].isna().all():
                    raise ValueError("The text and target columns must contain values.")
                with database.get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        "INSERT INTO dataset_uploads (filename, total_records, uploaded_by) VALUES (%s, %s, %s)",
                        (secure_filename(uploaded.filename), len(full_frame), session["user_id"]),
                    )
                    conn.commit()
                session["dataset_path"] = str(path.resolve())
                flash(f"Uploaded {len(full_frame):,} records ({text_col} / {target_col}).", "success")
                return redirect(url_for("dataset"))
            except (pd.errors.ParserError, UnicodeDecodeError, ValueError, OSError) as exc:
                path.unlink(missing_ok=True)
                flash(f"Could not use this CSV: {exc}", "danger")
            except MySQLError as exc:
                path.unlink(missing_ok=True)
                _database_error(exc)
    return render_template("upload.html")


@app.get("/dataset")
@login_required
def dataset():
    try:
        frame, text_col, target_col = _read_dataset()
        missing = frame.isna().sum().to_dict()
        distribution = frame[target_col].dropna().astype(str).value_counts().to_dict()
        preview = frame.head(100).fillna("").to_dict(orient="records")
        return render_template(
            "dataset.html", columns=list(frame.columns), rows=preview, total_rows=len(frame),
            missing=missing, distribution=distribution, text_col=text_col, target_col=target_col,
        )
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        flash(f"Unable to read the dataset: {exc}", "danger")
        return render_template(
            "dataset.html", columns=[], rows=[], total_rows=0, missing={}, distribution={},
            text_col="—", target_col="—",
        )


@app.get("/preprocessing")
@login_required
def preprocessing_page():
    try:
        frame, text_col, target_col = _read_dataset()
        processed, removed = prepare_dataset(frame, text_col, target_col)
        examples = [
            {"original": str(original), "cleaned": clean_text(original)}
            for original in frame[text_col].dropna().head(12)
        ]
        return render_template(
            "preprocessing.html", examples=examples, original_count=len(frame),
            cleaned_count=len(processed), removed_count=removed,
            missing_count=int(frame[text_col].isna().sum() + frame[target_col].isna().sum()),
        )
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        flash(f"Unable to preprocess the dataset: {exc}", "danger")
        return render_template("preprocessing.html", examples=[], original_count=0, cleaned_count=0, removed_count=0, missing_count=0)


@app.route("/training", methods=["GET", "POST"])
@login_required
def training():
    result = None
    if request.method == "POST":
        try:
            result = run_training(_get_dataset_path(), MODEL_DIR)
            flash("KNN training completed successfully.", "success")
        except Exception as exc:
            logger.exception("Model training failed")
            flash(f"Training failed: {exc}", "danger")
    if result is None:
        result = _performance()
    return render_template("training.html", result=result)


@app.route("/testing", methods=["GET", "POST"])
@login_required
def testing():
    result = None
    if request.method == "POST":
        try:
            result = run_testing(MODEL_DIR, GRAPH_DIR)
            with database.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO model_performance (accuracy, `precision`, recall, f1_score) "
                    "VALUES (%s, %s, %s, %s)",
                    (result["accuracy"], result["precision"], result["recall"], result["f1_score"]),
                )
                conn.commit()
            flash("Testing completed using the reserved test split.", "success")
        except Exception as exc:
            logger.exception("Model testing failed")
            flash(f"Testing failed: {exc}", "danger")
    if result is None:
        result = _performance()
    return render_template("testing.html", result=result)


@app.get("/performance")
@login_required
def performance():
    result = _performance()
    graphs = {
        key: (GRAPH_DIR / filename).is_file()
        for key, filename in {
            "metrics": "metrics.png", "confusion": "confusion_matrix.png",
            "split": "data_split.png", "categories": "category_distribution.png",
        }.items()
    }
    return render_template("performance.html", result=result, graphs=graphs)


@app.get("/graphs/<filename>")
@login_required
def static_graph(filename):
    allowed_graphs = {
        "metrics": "metrics.png",
        "confusion": "confusion_matrix.png",
        "split": "data_split.png",
        "categories": "category_distribution.png",
    }
    if filename not in allowed_graphs:
        return "", 404
    return send_from_directory(str(GRAPH_DIR), allowed_graphs[filename])


@app.route("/prediction", methods=["GET", "POST"])
@login_required
def prediction():
    predicted = None
    original_text = ""
    if request.method == "POST":
        original_text = request.form.get("text", "").strip()
        if not original_text or len(original_text) > 5000:
            flash("Enter text of up to 5,000 characters.", "warning")
        else:
            try:
                predicted = predict_category(original_text, MODEL_DIR)
                with database.get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        "INSERT INTO prediction_history (user_id, input_text, predicted_category) VALUES (%s, %s, %s)",
                        (session["user_id"], original_text, predicted),
                    )
                    conn.commit()
            except FileNotFoundError:
                flash("Train the model before making a prediction.", "warning")
            except MySQLError as exc:
                _database_error(exc)
    return render_template("prediction.html", predicted=predicted, original_text=original_text)


@app.get("/history")
@login_required
def history():
    try:
        with database.get_connection() as conn:
            cursor = conn.cursor(dictionary=True)
            cursor.execute(
                "SELECT input_text, predicted_category, predicted_at FROM prediction_history "
                "WHERE user_id = %s ORDER BY predicted_at DESC LIMIT 200",
                (session["user_id"],),
            )
            rows = cursor.fetchall()
    except MySQLError as exc:
        _database_error(exc)
        rows = []
    return render_template("history.html", rows=rows)


if __name__ == "__main__":
    serve(
        app,
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
    )
