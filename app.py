import io
import json
import logging
import hmac
import os
import re
import secrets
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

from flask import Flask, abort, flash, jsonify, redirect, render_template, request, send_file, session, url_for
from pandas.errors import ParserError
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import BASE_DIR, MAX_INPUT_LENGTH, MIN_ARTICLE_WORDS, MIN_INPUT_LENGTH, SECRET_KEY
from database.auth import authenticate_user, create_user
from database.mongodb import get_dashboard_data, get_history, save_prediction
from ml.analysis import analyze_text, detect_language, summarize_article
from ml.dataset_report import get_dataset_summary
from ml.predict import predict_news, preload_model
from news_fetcher import fetch_article_details

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    preload_model()
except FileNotFoundError as exc:
    logger.warning("Model artifacts are unavailable at startup: %s", exc)

app = Flask(__name__)
app.config["SECRET_KEY"] = SECRET_KEY
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.getenv("FLASK_HTTPS_ONLY", "").lower() in {"1", "true", "yes"}


@app.context_processor
def inject_account_context():
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(32)
    return {"current_user": session.get("user"), "csrf_token": session["csrf_token"]}


def _validate_csrf_token():
    supplied_token = request.form.get("csrf_token", "")
    expected_token = session.get("csrf_token", "")
    if not expected_token or not hmac.compare_digest(supplied_token, expected_token):
        abort(400, description="The form expired. Reload the page and try again.")


def _safe_next_url(candidate):
    if not candidate:
        return url_for("profile_page")
    parsed = urlsplit(candidate)
    if parsed.scheme or parsed.netloc or not candidate.startswith("/") or candidate.startswith("//") or "\\" in candidate:
        return url_for("profile_page")
    return candidate


def _current_user_id():
    user = session.get("user")
    return user.get("id") if isinstance(user, dict) else None


def validate_news_input(news_text):
    if not news_text or not str(news_text).strip():
        return "Please enter a news article."
    if len(str(news_text).strip()) < MIN_INPUT_LENGTH:
        return "Please enter a longer news article for better analysis."
    if len(str(news_text)) > MAX_INPUT_LENGTH:
        return "News article is too long. Please shorten the text."
    if len(str(news_text).split()) < MIN_ARTICLE_WORDS:
        return f"Please paste the full article (at least {MIN_ARTICLE_WORDS} words). Short headlines do not provide enough context for reliable classification."
    return None


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/signup", methods=["GET", "POST"])
def signup_page():
    if request.method == "POST":
        _validate_csrf_token()
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if len(name) < 2 or len(name) > 80:
            flash("Enter a name between 2 and 80 characters.", "error")
        elif len(email) > 160 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            flash("Enter a valid email address.", "error")
        elif len(password) < 10 or len(password) > 128:
            flash("Choose a password between 10 and 128 characters.", "error")
        elif password != confirm_password:
            flash("The passwords do not match.", "error")
        else:
            user = create_user(name, email, password)
            if user is None:
                flash("An account with that email already exists. Log in instead.", "error")
            else:
                session.clear()
                session["user"] = user
                flash("Your account is ready.", "success")
                return redirect(url_for("profile_page"))
    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login_page():
    next_url = _safe_next_url(request.values.get("next", ""))
    if request.method == "POST":
        _validate_csrf_token()
        user = authenticate_user(request.form.get("email", ""), request.form.get("password", ""))
        if user is None:
            flash("Email or password is incorrect.", "error")
        else:
            session.clear()
            session["user"] = user
            flash("You are logged in.", "success")
            return redirect(next_url)
    return render_template("login.html", next_url=next_url)


@app.route("/logout", methods=["POST"])
def logout():
    _validate_csrf_token()
    session.clear()
    flash("You are logged out.", "success")
    return redirect(url_for("home"))


@app.route("/check")
def check_news_page():
    return render_template("check_news.html", min_article_words=MIN_ARTICLE_WORDS)


@app.route("/result")
def result_page():
    return render_template("result.html")


@app.route("/history")
def history_page():
    history = get_history(limit=30, user_id=_current_user_id())
    return render_template("history.html", history=history)


@app.route("/dashboard")
def dashboard_page():
    user_id = _current_user_id()
    dashboard_data = get_dashboard_data(user_id=user_id)
    recent_history = get_history(limit=5, user_id=user_id)
    return render_template("dashboard.html", dashboard_data=dashboard_data, recent_history=recent_history)


@app.route("/profile")
def profile_page():
    if not session.get("user"):
        return redirect(url_for("login_page", next=request.path))
    profile_stats = get_dashboard_data(user_id=_current_user_id())["application_stats"]
    return render_template("profile.html", profile_stats=profile_stats)


@app.route("/about")
def about_page():
    return render_template("about.html")


@app.route("/modules")
def modules_page():
    modules = [
        ("01", "Home", "Overview and quick access to the main tools.", "/"),
        ("02", "User Authentication", "Register, log in, and access your account.", "/login"),
        ("03", "News Detection", "Classify an article as likely real or likely fake.", "/check"),
        ("04", "News Source Analysis", "Inspect publisher, author, date, and source URL.", "/check"),
        ("05", "NLP Text Analysis", "Review language, sentiment, keywords, and article statistics.", "/check"),
        ("06", "Explainable AI", "See the terms that most influenced the model prediction.", "/check"),
        ("07", "Model Comparison", "Compare accuracy, precision, recall, and F1 scores.", "/models"),
        ("08", "Prediction History", "Review previous checks and their results.", "/history"),
        ("09", "Analytics Dashboard", "Explore prediction activity and model performance.", "/dashboard"),
        ("10", "Dataset Management", "Inspect records, labels, missing values, and duplicates.", "/dataset"),
        ("11", "AI News Summarizer", "Create a short extractive summary of a long article.", "/check"),
        ("12", "Keyword & Entity Extraction", "Find repeated keywords and capitalized name phrases.", "/check"),
        ("13", "Multi-Language Detection", "Identify language and show whether the model supports it.", "/check"),
        ("14", "PDF Report Generation", "Download a report with prediction and analysis details.", "/check"),
        ("15", "User Profile & Settings", "Manage profile preferences and privacy options.", "/profile"),
        ("16", "About", "Read about methodology, limitations, and the project.", "/about"),
    ]
    return render_template("modules.html", modules=modules)


@app.route("/models")
def models_page():
    metrics_path = Path(__file__).resolve().parent / "ml" / "models" / "metrics.json"
    try:
        with metrics_path.open("r", encoding="utf-8") as file:
            metrics = json.load(file)
    except (OSError, json.JSONDecodeError):
        metrics = {"best_model": None, "results": []}
    return render_template("models.html", metrics=metrics)


@app.route("/dataset")
def dataset_page():
    try:
        dataset = get_dataset_summary()
        error = None
    except (OSError, ValueError, ParserError) as exc:
        dataset = None
        error = str(exc)
    return render_template("dataset.html", dataset=dataset, error=error)


@app.route("/health")
def health_check():
    return jsonify({"status": "ok"})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    raw_news = data.get("news") or request.form.get("news") or ""
    news_text = raw_news.strip() if isinstance(raw_news, str) else ""

    validation_error = validate_news_input(news_text)
    if validation_error:
        return jsonify({"success": False, "error": validation_error}), 400

    try:
        language_code, language_name = detect_language(news_text)
        if language_code != "en":
            analysis = analyze_text(news_text)
            return jsonify({
                "success": False,
                "error": f"The model currently supports English articles. Detected language: {language_name}.",
                "analysis": analysis,
                "nlp_analysis": analysis,
            }), 422
        result = predict_news(news_text)
        analysis = result.get("analysis") or analyze_text(news_text)
        source = data.get("source") if isinstance(data.get("source"), dict) else {}
        entities = analysis.get("entities", {})
        keywords = [item["word"] for item in analysis.get("keywords", [])]
        explainability = result.get("explainability") or {
            "important_features": result.get("top_features", []),
            "positive_features": [],
            "negative_features": [],
        }
        result.update({
            "analysis": analysis,
            "nlp_analysis": analysis,
            "keywords": keywords,
            "entities": entities,
            "explainability": explainability,
            "source": source,
        })
        if data.get("save_history", True) is not False:
            save_prediction(
                news_text,
                result["prediction"],
                result["label"],
                result["fake_probability"],
                result["real_probability"],
                result["confidence"],
                user_id=_current_user_id(),
                nlp_analysis=analysis,
                keywords=keywords,
                entities=entities,
                explainability=explainability,
                source=source,
            )
        return jsonify({"success": True, **result}), 200
    except FileNotFoundError as exc:
        logger.warning("Model not found: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        logger.exception("Prediction failed")
        return jsonify({"success": False, "error": "Prediction could not be completed. Please try again."}), 500


@app.route("/api/analyze-text", methods=["POST"])
def api_analyze_text():
    data = request.get_json(silent=True) or {}
    raw_news = data.get("news") or ""
    news_text = raw_news.strip() if isinstance(raw_news, str) else ""
    if not news_text or len(news_text) > MAX_INPUT_LENGTH:
        return jsonify({"success": False, "error": "Enter article text under 20,000 characters."}), 400
    analysis = analyze_text(news_text)
    return jsonify({"success": True, "analysis": analysis, "nlp_analysis": analysis, **analysis}), 200


@app.route("/api/summarize", methods=["POST"])
def api_summarize():
    data = request.get_json(silent=True) or {}
    raw_news = data.get("news") or ""
    news_text = raw_news.strip() if isinstance(raw_news, str) else ""
    if not news_text or len(news_text) > MAX_INPUT_LENGTH:
        return jsonify({"success": False, "error": "Enter article text under 20,000 characters."}), 400
    return jsonify({"success": True, **summarize_article(news_text)}), 200


def _build_pdf_report(data, news_text, prediction):
    def safe_text(value):
        value = str(value or "").encode("latin-1", errors="replace").decode("latin-1")
        return escape(value).replace("\n", "<br/>")

    styles = getSampleStyleSheet()
    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=letter, title="FactCheck AI Analysis Report")
    story = [
        Paragraph("FACTCHECK AI", styles["Title"]),
        Paragraph("AI-POWERED FAKE NEWS DETECTION SYSTEM", styles["Heading2"]),
        Paragraph(f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", styles["Normal"]),
        Spacer(1, 14),
    ]
    source = data.get("source") if isinstance(data.get("source"), dict) else {}
    article_title = source.get("title") or data.get("title") or "Not provided"
    story.extend([
        Paragraph("ARTICLE INFORMATION", styles["Heading2"]),
        Paragraph(f"Title: {safe_text(article_title)}", styles["BodyText"]),
        Spacer(1, 6),
        Paragraph("Article:", styles["BodyText"]),
        Paragraph(safe_text(news_text), styles["BodyText"]),
        Spacer(1, 12),
        Paragraph("PREDICTION", styles["Heading2"]),
    ])
    summary_table = Table([
        ["Prediction", f"LIKELY {prediction}"],
        ["Confidence", f"{safe_text(data.get('confidence'))}%"],
    ], colWidths=[110, 390])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e8eef0")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1d292b")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5d8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.extend([summary_table, Spacer(1, 12)])

    if source:
        story.append(Paragraph("SOURCE ANALYSIS", styles["Heading2"]))
        for key, label in (("site_name", "Publisher"), ("author", "Author"), ("published_at", "Published"), ("canonical_url", "URL")):
            if source.get(key):
                story.append(Paragraph(f"{label}: {safe_text(source[key])}", styles["BodyText"]))

    analysis = data.get("nlp_analysis") or data.get("analysis") or {}
    if isinstance(analysis, dict):
        sentiment_percentages = analysis.get("sentiment_percentages", {})
        story.extend([
            Spacer(1, 10),
            Paragraph("NLP TEXT ANALYSIS", styles["Heading2"]),
            Paragraph(
                f"Word Count: {safe_text(analysis.get('word_count'))} | "
                f"Sentence Count: {safe_text(analysis.get('sentence_count'))} | "
                f"Character Count: {safe_text(analysis.get('character_count'))} | "
                f"Paragraph Count: {safe_text(analysis.get('paragraph_count'))}",
                styles["BodyText"],
            ),
            Paragraph(
                f"Language: {safe_text(analysis.get('language'))} | "
                f"Average Sentence Length: {safe_text(analysis.get('average_sentence_length'))} | "
                f"Sentiment: {safe_text(analysis.get('sentiment'))} | "
                f"Readability (Flesch): {safe_text(analysis.get('readability_score') or 'Not available')}",
                styles["BodyText"],
            ),
            Paragraph(
                "Sentiment: " + " | ".join(
                    f"{key.title()} {value}%" for key, value in sentiment_percentages.items()
                ),
                styles["BodyText"],
            ),
        ])

    keywords = data.get("keywords") or [item.get("word", "") for item in analysis.get("keywords", []) if isinstance(item, dict)]
    story.extend([Spacer(1, 10), Paragraph("KEYWORDS", styles["Heading2"])])
    story.append(Paragraph(safe_text(", ".join(item.get("word", "") if isinstance(item, dict) else item for item in keywords) or "None detected"), styles["BodyText"]))

    entities = data.get("entities") or analysis.get("entities", {})
    story.extend([Spacer(1, 10), Paragraph("NAMED ENTITIES", styles["Heading2"])])
    for key, label in (("people", "People"), ("organizations", "Organizations"), ("locations", "Locations"), ("dates", "Dates")):
        story.append(Paragraph(f"{label}: {safe_text(', '.join(entities.get(key, [])) or 'None detected')}", styles["BodyText"]))

    explainability = data.get("explainability") or {}
    features = explainability.get("important_features") or data.get("top_features") or []
    story.extend([Spacer(1, 10), Paragraph("EXPLAINABLE AI", styles["Heading2"])])
    for feature in features:
        if isinstance(feature, dict):
            story.append(Paragraph(
                f"{safe_text(feature.get('term'))}: {safe_text(feature.get('direction'))} "
                f"({safe_text(feature.get('score'))})",
                styles["BodyText"],
            ))
    if not features:
        story.append(Paragraph("The selected model does not expose feature coefficients for this prediction.", styles["BodyText"]))

    story.extend([
        Spacer(1, 10),
        Paragraph("MODEL INFORMATION", styles["Heading2"]),
        Paragraph(f"Model: {safe_text(data.get('model_name') or 'Not available')} | Feature Extraction: TF-IDF", styles["BodyText"]),
        Spacer(1, 12),
        Paragraph("DISCLAIMER", styles["Heading2"]),
        Paragraph(
            "This classification is generated by a machine-learning model and should not be treated as definitive proof "
            "that an article is true or false. Important information should be verified using reliable sources.",
            styles["Italic"],
        ),
    ])
    document.build(story)
    buffer.seek(0)
    return buffer


@app.route("/api/report.pdf", methods=["POST"])
def api_report_pdf():
    data = request.get_json(silent=True) or {}
    raw_news = data.get("news")
    if not isinstance(raw_news, str):
        return jsonify({"success": False, "error": "A completed prediction and article text are required."}), 400
    news_text = raw_news.strip()
    prediction = str(data.get("prediction") or "").upper()
    if not news_text or len(news_text) > MAX_INPUT_LENGTH or prediction not in {"REAL", "FAKE"}:
        return jsonify({"success": False, "error": "A completed prediction and article text are required."}), 400

    try:
        buffer = _build_pdf_report(data, news_text, prediction)
    except Exception:
        logger.exception("PDF report generation failed")
        return jsonify({"success": False, "error": "The PDF report could not be generated. Please try again."}), 500
    return send_file(buffer, mimetype="application/pdf", as_attachment=True, download_name="factcheck-ai-report.pdf")


@app.route("/api/extract-url", methods=["POST"])
def api_extract_url():
    data = request.get_json(silent=True) or {}
    try:
        article = fetch_article_details(data.get("url", ""))
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        logger.warning("Article URL could not be loaded: %s", exc)
        return jsonify({"success": False, "error": "The article could not be loaded. Check the URL and try again."}), 400
    return jsonify({"success": True, "news": article["text"], "source": article["metadata"], "url": article["url"]}), 200


@app.errorhandler(404)
def page_not_found(error):
    return render_template("404.html", message="Page not found."), 404


@app.errorhandler(500)
def internal_server_error(error):
    return render_template("404.html", message="Something went wrong on the server. Please try again later."), 500


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
