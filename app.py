
import os
import sqlite3
import markdown
import bleach
import re
import joblib

from pathlib import Path
from functools import wraps

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    session,
    url_for
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)


# =========================================================
# 1. APP CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

DATABASE = BASE_DIR / "database.db"

MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "fake_job_model.pkl"

VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"

THRESHOLDS_PATH = MODEL_DIR / "risk_thresholds.pkl"

app = Flask(__name__)

# Secret key for Flask sessions
app.secret_key = os.environ.get(
    "SECRET_KEY",
    "dev-only-change-this"
)


# =========================================================
# 2. LOAD ML MODEL AND RISK THRESHOLDS
# =========================================================

try:

    # Load trained machine learning model
    model = joblib.load(MODEL_PATH)

    # Load TF-IDF vectorizer
    vectorizer = joblib.load(VECTORIZER_PATH)

    # Load risk thresholds
    risk_thresholds = joblib.load(THRESHOLDS_PATH)

    LOW_THRESHOLD = float(
        risk_thresholds["low_threshold"]
    )

    HIGH_THRESHOLD = float(
        risk_thresholds["high_threshold"]
    )

    # Validate thresholds
    if not 0 <= LOW_THRESHOLD < HIGH_THRESHOLD <= 1:
        raise ValueError("Invalid risk thresholds.")

    # Find Fake Job class index
    fake_class_index = next(
        (
            index
            for index, label in enumerate(model.classes_)
            if str(label).strip() in ("1", "1.0")
        ),
        None
    )

    if fake_class_index is None:
        raise ValueError("Fake Job class (1) not found.")

    # Check probability support
    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "Model does not support predict_proba()."
        )

except Exception as error:

    raise RuntimeError(
        f"Model loading failed: {error}"
    )


# =========================================================
# 3. DATABASE CONNECTION
# =========================================================

def get_db_connection():

    # Connect to SQLite database
    conn = sqlite3.connect(DATABASE)

    # Enable foreign key support
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


# =========================================================
# 4. DATABASE INITIALIZATION
# =========================================================

def init_db():

    conn = get_db_connection()

    cursor = conn.cursor()

    try:

        # Create users table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        """)

        # Create analysis history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                job_description TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)

        # Check existing table columns
        cursor.execute(
            "PRAGMA table_info(analysis_history)"
        )

        columns = [
            column[1]
            for column in cursor.fetchall()
        ]

        # Add user_id if an older database does not have it
        if "user_id" not in columns:

            cursor.execute("""
                ALTER TABLE analysis_history
                ADD COLUMN user_id INTEGER REFERENCES users(id)
            """)

        # Create index for faster history queries
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_analysis_user
            ON analysis_history(user_id)
        """)

        conn.commit()

    except Exception:

        conn.rollback()

        raise

    finally:

        conn.close()


# =========================================================
# 5. LOGIN REQUIRED DECORATOR
# =========================================================

def login_required(route_function):

    @wraps(route_function)
    def wrapper(*args, **kwargs):

        # Check whether the user is logged in
        if "user_id" not in session:

            return redirect(
                url_for("login")
            )

        return route_function(*args, **kwargs)

    return wrapper


# =========================================================
# 6. HOME
# =========================================================

@app.route("/")
def home():

    return redirect(
        url_for("login")
    )


# =========================================================
# 7. LOGIN
# =========================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    # Redirect logged-in users to dashboard
    if "user_id" in session:

        return redirect(
            url_for("dashboard")
        )

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        # Validate login fields
        if not username or not password:

            return (
                "Please enter username and password.",
                400
            )

        conn = get_db_connection()

        try:

            cursor = conn.cursor()

            cursor.execute("""
                SELECT id, username, password
                FROM users
                WHERE username = ?
            """, (username,))

            user = cursor.fetchone()

        finally:

            conn.close()

        # Verify entered password
        if user and check_password_hash(user[2], password):

            # Clear previous session data
            session.clear()

            session["user_id"] = user[0]

            session["username"] = user[1]

            return redirect(
                url_for("dashboard")
            )

        return (
            "Invalid username or password.",
            401
        )

    return render_template("login.html")


# =========================================================
# 8. SIGNUP
# =========================================================

@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        confirm_password = request.form.get(
            "confirm_password", ""
        )

        # Validate signup fields
        if not username or not password or not confirm_password:

            return (
                "All fields are required.",
                400
            )

        if len(username) < 3:

            return (
                "Username must contain at least 3 characters.",
                400
            )

        if len(password) < 8:

            return (
                "Password must contain at least 8 characters.",
                400
            )

        if password != confirm_password:

            return (
                "Passwords do not match.",
                400
            )

        # Hash password before storing it
        hashed_password = generate_password_hash(
            password
        )

        conn = get_db_connection()

        try:

            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO users (username, password)
                VALUES (?, ?)
            """, (
                username,
                hashed_password
            ))

            conn.commit()

            return redirect(
                url_for("login")
            )

        except sqlite3.IntegrityError:

            return (
                "Username already exists.",
                409
            )

        finally:

            conn.close()

    return render_template("signup.html")


# =========================================================
# 9. DASHBOARD
# =========================================================

@app.route("/dashboard")
@login_required
def dashboard():

    # Get currently logged-in user's ID
    user_id = session["user_id"]

    conn = get_db_connection()

    try:

        cursor = conn.cursor()

        # Fetch dashboard statistics
        cursor.execute("""
            SELECT

                COUNT(*) AS total_analyses,

                SUM(CASE
                    WHEN prediction = 'LOW RISK'
                    THEN 1 ELSE 0
                END) AS low_risk_jobs,

                SUM(CASE
                    WHEN prediction = 'MEDIUM RISK'
                    THEN 1 ELSE 0
                END) AS medium_risk_jobs,

                SUM(CASE
                    WHEN prediction = 'HIGH RISK'
                    THEN 1 ELSE 0
                END) AS high_risk_jobs

            FROM analysis_history

            WHERE user_id = ?

        """, (user_id,))

        result = cursor.fetchone()

        # Convert NULL values to zero
        total_analyses = result[0] or 0

        low_risk_jobs = result[1] or 0

        medium_risk_jobs = result[2] or 0

        high_risk_jobs = result[3] or 0

    finally:

        conn.close()

    # Calculate HIGH RISK percentage
    high_risk_rate = (
        (high_risk_jobs / total_analyses) * 100
        if total_analyses > 0
        else 0
    )

    return render_template(
        "dashboard.html",
        username=session.get("username"),
        total_analyses=total_analyses,
        low_risk_jobs=low_risk_jobs,
        medium_risk_jobs=medium_risk_jobs,
        high_risk_jobs=high_risk_jobs,
        high_risk_rate=f"{high_risk_rate:.1f}%"
    )



# =========================================================
# 10. SUSPICIOUS PHRASE DETECTION
# =========================================================

SUSPICIOUS_PHRASES = [

    # Registration and payment warnings
    "registration fee",
    "security deposit",
    "refundable fee",
    "document verification payment",
    "verification payment",
    "refundable document verification",
    "onboarding fee",
    "job confirmation fee",
    "slot booking fee",
    "candidate registration payment",

    # General recruitment warning phrases
    "pay before joining",
    "payment before selection",
    "before joining",
    "guaranteed selection",
    "guaranteed income",
    "no interview required",
    "no experience required",
    "limited vacancies",
    "apply within 24 hours",
    "earn money daily",
    "upfront payment",
    "advance payment",
    "processing fee",
    "training fee",
    "job activation fee",
    "pay to get job",
    "whatsapp recruitment",
    "instant joining",
    "work from home guaranteed",

    # Money-mule and suspicious financial activity
    "forward payments",
    "forward funds",
    "designated processing partners",
    "personal bank account",
    "receive payments from clients",
    "commission on funds processed",
    "transfer money to partners",
    "receive and transfer money",
    "funds processed",

    # Early identity-information requests
    "full legal name",
    "date of birth",
    "id number",
    "government id",
    "government-issued id",
    "identification number",
    "passport number",
    "social security number",
    "national id",
    "identity documents",

    # Unpaid work and potentially exploitative assessments
    "unpaid project",
    "unpaid work",
    "two-week design project",
    "two week design project",
    "active client account",
    "active client accounts",
    "work for an active client",
    "unpaid client project",

    # Fake-check and overpayment scam indicators
    "deposit the check",
    "deposit a check",
    "wire the difference",
    "wire the remaining amount",
    "wire the portion",
    "send excess funds",
    "return excess funds",
    "equipment stipend by check",
    "deposit and wire",
    "check for equipment",
    "transfer money to our vendor",
    "send money to the approved vendor",
    "purchase equipment using the check",

    # Sensitive financial document requests
    "bank statement",
    "recent bank statement",
    "bank account statement",
    "photo of your government-issued id",
    "send your government-issued id",
    "email your identity documents",

    # Mandatory paid training and onboarding
    "required paid course",
    "mandatory paid course",
    "paid style-guide course",
    "onboarding course fee",
    "course fee deducted from your first payment",
    "deducted from your first payment",
    "training cost deducted from salary",
    "pay for onboarding",

    # Suspicious messaging-app recruitment
    "interviews are conducted by our recruiting team on telegram",
    "interviews are conducted on telegram",
    "interviews on telegram",
    "interview via telegram",
    "recruiting team on telegram",
    "telegram chat interview",
    "successful chat interview",
    "offered the role immediately",
    "immediate job offer",
    "onboarding documents by direct message",
    "onboarding documents through direct message",
    "recruitment through telegram",

     # Suspicious home-based reshipping activities
    "receive product shipments at your home address",
    "receive packages at home",
     "receive shipments at home",
    "repackage approved items",
    "ship them onward",
    "ship packages within 48 hours",
    "prepaid shipping labels",
"home-based quality inspector",
"package forwarding",
"reshipping program",
"receive and forward packages",
         "forward packages to customers",
         "home-based package inspection",
]


# Strong indicators that may override a LOW ML classification
STRONG_SCAM_PHRASES = [

    "background verification fee",
    "background check fee",
    "verification fee before offer",
    "fee before offer letter",
    "payment before joining",
    "pay to secure the position",
    "refundable document verification fee",
    "onboarding payment",
    "job confirmation fee",
    "candidate registration payment",


]


# Contextual indicators requiring additional investigation
CONTEXTUAL_SCAM_PHRASES = [

    "purchase a required software bundle",
    "purchase required software",
    "buy required software",
    "purchase equipment upfront",
    "buy equipment before joining",
    "pay upfront for equipment",
    "reimbursed in your first paycheck",
    "reimbursement in your first paycheck",
    "approved vendor for software",
    "required software purchase",

]


def highlight_suspicious_phrases(text):

    # Sort phrases by length
    # Longer phrases are checked first
    phrases = sorted(
        SUSPICIOUS_PHRASES,
        key=len,
        reverse=True
    )

    # Create case-insensitive regex pattern
    pattern = re.compile(
        r"\b(?:"
        + "|".join(
            re.escape(phrase)
            for phrase in phrases
        )
        + r")\b",
        re.IGNORECASE
    )

    # Find suspicious phrases
    detected_phrases = [
        match.group(0)
        for match in pattern.finditer(text)
    ]

    # Remove duplicate phrases while preserving order
    detected_phrases = list(
        dict.fromkeys(
            phrase.lower()
            for phrase in detected_phrases
        )
    )

    # Highlight suspicious phrases
    highlighted_text = pattern.sub(
        lambda match: (
            '<span class="suspicious-phrase">'
            + match.group(0)
            + '</span>'
        ),
        text
    )

    return highlighted_text, detected_phrases


# =========================================================
# 11. ANALYZE JOB
# =========================================================

@app.route("/analyze", methods=["GET", "POST"])
@login_required
def analyze():

    # Display analysis form
    if request.method == "GET":

        return render_template(
            "analyze.html"
        )

    # -----------------------------------------------------
    # GET JOB DESCRIPTION
    # -----------------------------------------------------

    job_description = request.form.get(
        "job_description", ""
    ).strip()

    # Validate job description
    if len(job_description) < 30:

        return (
            "Please enter a job description with at least 30 characters.",
            400
        )

    # Get optional fields
    title = request.form.get(
        "title", ""
    ).strip()

    company_profile = request.form.get(
        "company_profile", ""
    ).strip()

    requirements = request.form.get(
        "requirements", ""
    ).strip()

    benefits = request.form.get(
        "benefits", ""
    ).strip()

    # Combine fields in the same order as training
    analysis_text = " ".join([
        title,
        company_profile,
        job_description,
        requirements,
        benefits
    ]).strip()

    # -----------------------------------------------------
    # MACHINE LEARNING PREDICTION
    # -----------------------------------------------------

    try:

        # Convert text into TF-IDF features
        job_vector = vectorizer.transform([
            analysis_text
        ])

        # Get probabilities for all classes
        probabilities = model.predict_proba(
            job_vector
        )[0]

        # Extract Fake Job probability
        fake_probability = float(
            probabilities[fake_class_index]
        )

        # Get predicted ML class
        predicted_class = model.predict(
            job_vector
        )[0]

        # DEBUGGING LOGS
        app.logger.info(
            "========== MODEL DEBUG =========="
        )

        app.logger.info(
            "Model classes: %s",
            model.classes_
        )

        app.logger.info(
            "Fake class index: %s",
            fake_class_index
        )

        app.logger.info(
            "Predicted class: %s",
            predicted_class
        )

        app.logger.info(
            "All probabilities: %s",
            probabilities
        )

        app.logger.info(
            "Fake probability: %.4f",
            fake_probability
        )

        app.logger.info(
            "Low threshold: %.4f",
            LOW_THRESHOLD
        )

        app.logger.info(
            "High threshold: %.4f",
            HIGH_THRESHOLD
        )

        # -------------------------------------------------
        # RISK CLASSIFICATION
        # -------------------------------------------------

        if fake_probability < LOW_THRESHOLD:

            risk_level = "LOW RISK"

            risk_description = (
                "No strong fraud indicators were detected. "
                "This does not guarantee that the job is genuine. "
                "Always verify the employer independently."
            )

        elif fake_probability < HIGH_THRESHOLD:

            risk_level = "MEDIUM RISK"

            risk_description = (
                "Some suspicious indicators may be present. "
                "Verify the company, recruiter and job offer carefully."
            )

        else:

            risk_level = "HIGH RISK"

            risk_description = (
                "Strong indicators associated with fake jobs were detected. "
                "Avoid paying fees or sharing sensitive information."
            )

        # -------------------------------------------------
        # RULE-BASED RISK OVERRIDES
        # -------------------------------------------------

        # Normalize the complete submitted job text for phrase checks.
        normalized_analysis_text = analysis_text.lower()

        # Detect strong candidate-payment warning phrases.
        detected_strong_phrases = [
            phrase
            for phrase in STRONG_SCAM_PHRASES
            if phrase.lower() in normalized_analysis_text
        ]

        # Detect the three indicators commonly associated with
        # money-mule recruitment: personal account + moving money
        # for others + commission based on processed funds.
        personal_account_required = any(
            phrase in normalized_analysis_text
            for phrase in [
                "personal bank account",
                "personal account",
                "own bank account"
            ]
        )

        money_transfer_required = any(
            phrase in normalized_analysis_text
            for phrase in [
                "forward payments",
                "forward funds",
                "transfer funds",
                "transfer money",
                "designated processing partners",
                "receive and transfer money",
                "process payments through personal account"
            ]
        )

        commission_on_funds = (
            "commission" in normalized_analysis_text
            and any(
                phrase in normalized_analysis_text
                for phrase in [
                    "funds processed",
                    "payments processed",
                    "funds transferred",
                    "all funds processed"
                ]
            )
        )

        # Require all three money-mule indicators before overriding
        # to HIGH. A single mention of a bank account is not enough.
        if (
            personal_account_required
            and money_transfer_required
            and commission_on_funds
        ):
            risk_level = "HIGH RISK"
            risk_description = (
                "Multiple indicators of a potential money-mule "
                "recruitment scheme were detected. The posting involves "
                "a personal bank account, transferring funds and "
                "commission on processed money. Do not receive or "
                "transfer money for this employer. Verify the organization "
                "independently."
            )

        # Strong candidate-payment indicators should not remain LOW.
        elif detected_strong_phrases and risk_level == "LOW RISK":
            risk_level = "MEDIUM RISK"
            risk_description = (
                "A suspicious indicator related to candidate payments "
                "or verification was detected. Verify the employer "
                "independently before proceeding."
            )
        
        # -------------------------------------------------
        # HOME-BASED RESHIPPING / PARCEL-MULE DETECTION
        # -------------------------------------------------

        # Check whether the applicant must receive packages at home.
        home_package_receiving = any(
            phrase in normalized_analysis_text
            for phrase in [
                "receive product shipments at your home address",
                "receive packages at home",
                "receive shipments at home",
                "home address for deliveries",
                "packages delivered to your home"
            ]
        )

        # Check whether the applicant must forward or reship packages.
        package_forwarding = any(
            phrase in normalized_analysis_text
            for phrase in [
                "ship them onward",
                "repackage and ship",
                "forward packages",
                "reship packages",
                "ship packages to customers",
                "send packages onward",
                "repackage approved items"
            ]
        )

        # Escalate when both activities are required.
        # Receiving packages alone is not sufficient.
        if (
            home_package_receiving
            and package_forwarding
        ):
            risk_level = "HIGH RISK"

            risk_description = (
                "The posting requires you to receive products at your "
                "personal home address and forward or reship them. This "
                "pattern may be associated with parcel-mule or reshipping "
                "scams involving merchandise of uncertain origin. Do not "
                "accept or forward packages until the employer, goods "
                "ownership and business arrangement have been independently "
                "verified."
            )

        # -------------------------------------------------
        # EARLY IDENTITY-INFORMATION REQUEST DETECTION
        # -------------------------------------------------

        # These details can be legitimate during formal onboarding,
        # but requesting them at the initial application stage is risky.
        identity_information_requested = any(
            phrase in normalized_analysis_text
            for phrase in [
                "date of birth",
                "dob",
                "full legal name",
                "id number",
                "government id",
                "government-issued id",
                "identification number",
                "passport number",
                "social security number",
                "national id",
                "aadhaar number",
                "identity documents",
                "copy of your id"
            ]
        )

        # Look for wording that places the request at an early hiring stage.
        early_application_stage = (
            "with your application" in normalized_analysis_text
            or "with the application" in normalized_analysis_text
            or "application form" in normalized_analysis_text
            or "initial application" in normalized_analysis_text
            or "before the interview" in normalized_analysis_text
            or "before interview" in normalized_analysis_text
            or "before the offer" in normalized_analysis_text
            or "before offer" in normalized_analysis_text
            or "to speed up processing" in normalized_analysis_text
            or bool(
                re.search(
                    r"submit\s+.{0,100}\s+application",
                    normalized_analysis_text
                )
            )
        )

        # Identity information requested early should not remain LOW.
        # This rule raises the result to MEDIUM, not automatically HIGH.
        if (
            identity_information_requested
            and early_application_stage
            and risk_level == "LOW RISK"
        ):
            risk_level = "MEDIUM RISK"
            risk_description = (
                "The posting requests sensitive identity information, "
                "such as date of birth or identification details, during "
                "the early application stage. Do not submit these details "
                "until you have independently verified the employer and "
                "the reason for collecting them."
            )

        # -------------------------------------------------
        # EXTENDED UNPAID CLIENT-WORK DETECTION
        # -------------------------------------------------

        # An unpaid assessment by itself is not proof of fraud.
        # Raise LOW to MEDIUM only when unpaid work is combined
        # with a substantial duration and/or real client work.
        unpaid_work_requested = any(
            phrase in normalized_analysis_text
            for phrase in [
                "unpaid",
                "without pay",
                "without compensation",
                "no compensation",
                "uncompensated"
            ]
        )

        extended_project = any(
            phrase in normalized_analysis_text
            for phrase in [
                "two-week",
                "two week",
                "2-week",
                "2 week",
                "three-week",
                "three week",
                "3-week",
                "3 week",
                "four-week",
                "four week",
                "4-week",
                "4 week",
                "one-month",
                "one month",
                "month-long",
                "month long",
                "weeks of work",
                "multiple weeks"
            ]
        )

        real_client_work = any(
            phrase in normalized_analysis_text
            for phrase in [
                "active client account",
                "active client accounts",
                "real client",
                "actual client",
                "client project",
                "client work",
                "live client",
                "commercial project",
                "active client"
            ]
        )

        hiring_decision_linked = any(
            phrase in normalized_analysis_text
            for phrase in [
                "hiring decision",
                "hiring decision strongly",
                "considered strongly",
                "strongly in the hiring",
                "evaluation process",
                "selection decision"
            ]
        )

        # Require unpaid work plus both substantial duration and
        # a real-client/commercial-work indicator to reduce false positives.
        if (
            unpaid_work_requested
            and extended_project
            and real_client_work
            and risk_level == "LOW RISK"
        ):
            risk_level = "MEDIUM RISK"
            risk_description = (
                "The posting requests an extended unpaid project "
                "involving real or active client work. This may expose "
                "applicants to unpaid commercial work. Ask whether the "
                "assignment is hypothetical, how the work will be used, "
                "and whether compensation or ownership protections apply."
            )

        # A shorter unpaid assessment linked to the hiring decision
        # should still be reviewed, but is not automatically high risk.
        elif (
            unpaid_work_requested
            and hiring_decision_linked
            and risk_level == "LOW RISK"
        ):
            risk_level = "MEDIUM RISK"
            risk_description = (
                "The hiring process includes unpaid assessment work that "
                "influences the selection decision. Clarify the expected "
                "time commitment and whether the assignment uses real "
                "business or client work."
            )

        # -------------------------------------------------
        # TELEGRAM-BASED SUSPICIOUS RECRUITMENT DETECTION
        # -------------------------------------------------

        # Telegram alone is not proof of fraud. Require a combination
        # of an off-platform interview, immediate offer and DM onboarding.
        telegram_interview = any(
            phrase in normalized_analysis_text
            for phrase in [
                "interviews are conducted by our recruiting team on telegram",
                "interviews are conducted on telegram",
                "interviews on telegram",
                "interview via telegram",
                "recruiting team on telegram",
                "telegram chat interview"
            ]
        )

        immediate_job_offer = any(
            phrase in normalized_analysis_text
            for phrase in [
                "offered the role immediately",
                "immediate job offer",
                "offered the position immediately",
                "receive the role immediately",
                "offered employment immediately"
            ]
        )

        direct_message_onboarding = any(
            phrase in normalized_analysis_text
            for phrase in [
                "onboarding documents by direct message",
                "onboarding documents through direct message",
                "onboarding documents by dm",
                "documents sent by direct message",
                "documents through dm",
                "receive your onboarding documents by direct message"
            ]
        )

        # Log each condition to diagnose rule matching in the Flask terminal.
        app.logger.info(
            "Telegram rule checks: interview=%s, immediate_offer=%s, "
            "direct_message_onboarding=%s",
            telegram_interview,
            immediate_job_offer,
            direct_message_onboarding
        )

        # Escalate only when all three indicators appear together.
        if (
            telegram_interview
            and immediate_job_offer
            and direct_message_onboarding
        ):
            risk_level = "HIGH RISK"
            risk_description = (
                "Multiple suspicious recruitment indicators were detected: "
                "the interview is conducted through Telegram, an immediate "
                "job offer is promised after a chat interview, and onboarding "
                "documents are sent through direct messages. Verify the "
                "employer using independently confirmed official contact "
                "details before sharing personal information."
            )

        # Convert probability into percentage
        fake_probability_percent = (
            fake_probability * 100
        )

    except Exception:

        app.logger.exception(
            "Job prediction failed"
        )

        return (
            "Unable to analyze this job description.",
            500
        )

    # -----------------------------------------------------
    # SUSPICIOUS PHRASE DETECTION
    # -----------------------------------------------------

    # Detect suspicious phrases in submitted description
    highlighted_text, detected_phrases = (
        highlight_suspicious_phrases(
            job_description
        )
    )

    # -----------------------------------------------------
    # MARKDOWN CONVERSION
    # -----------------------------------------------------

    # Convert highlighted Markdown into HTML
    job_description_html = markdown.markdown(
        highlighted_text,
        extensions=[
            "extra",
            "nl2br"
        ]
    )

    # -----------------------------------------------------
    # HTML SANITIZATION
    # -----------------------------------------------------

    # Allowed HTML tags
    allowed_tags = [
        "p",
        "br",
        "strong",
        "em",
        "b",
        "i",
        "ul",
        "ol",
        "li",
        "h1",
        "h2",
        "h3",
        "blockquote",
        "code",
        "pre",
        "hr",
        "span"
    ]

    # Sanitize generated HTML
    job_description_html = bleach.clean(
        job_description_html,
        tags=allowed_tags,
        attributes={
            "span": ["class"]
        },
        strip=True
    )

    # -----------------------------------------------------
    # SAVE ANALYSIS IN DATABASE
    # -----------------------------------------------------

    conn = get_db_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO analysis_history (
                user_id,
                job_description,
                prediction,
                confidence
            )
            VALUES (?, ?, ?, ?)
        """, (
            session["user_id"],
            job_description,
            risk_level,
            fake_probability_percent
        ))

        conn.commit()

    except Exception:

        conn.rollback()

        app.logger.exception(
            "Unable to save analysis history"
        )

        return (
            "Analysis completed, but saving history failed.",
            500
        )

    finally:

        conn.close()

    # -----------------------------------------------------
    # DISPLAY RESULT PAGE
    # -----------------------------------------------------

    return render_template(
        "result.html",

        job_description=job_description,

        job_description_html=job_description_html,

        detected_phrases=detected_phrases,

        prediction=risk_level,

        risk_level=risk_level,

        risk_description=risk_description,

        fake_probability=f"{fake_probability_percent:.2f}%",

        confidence=f"{fake_probability_percent:.2f}%"
    )


# =========================================================
# 12. HISTORY
# =========================================================

@app.route("/history")
@login_required
def history():

    user_id = session["user_id"]

    conn = get_db_connection()

    try:

        cursor = conn.cursor()

        # Fetch only logged-in user's analyses
        cursor.execute("""
            SELECT
                id,
                job_description,
                prediction,
                confidence,
                created_at

            FROM analysis_history

            WHERE user_id = ?

            ORDER BY id DESC

        """, (user_id,))

        analyses = cursor.fetchall()

    finally:

        conn.close()

    return render_template(
        "history.html",
        analyses=analyses
    )


# =========================================================
# 13. LOGOUT
# =========================================================

@app.route("/logout")
@login_required
def logout():

    # Clear all session data
    session.clear()

    return redirect(
        url_for("login")
    )


# =========================================================
# 14. RUN APPLICATION
# =========================================================

# Initialize database tables
init_db()

if __name__ == "__main__":

    # Run Flask application locally
    app.run(
        debug=True,
        port=5001
    )
