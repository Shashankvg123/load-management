# app.py
from flask import Flask, request, render_template, jsonify
from datetime import datetime
import joblib
import numpy as np

from models import Session, User, Log, Prediction

app = Flask(__name__)

# --- Try to load the trained model; fall back to a rule-based recommendation if unavailable ---
try:
    model = joblib.load("model.joblib")
except Exception:
    model = None

# --- Helpers ------------------------------------------------------------------------------

def get_or_create_demo_user(session):
    """Ensure at least one user exists (demo flow)."""
    user = session.query(User).first()
    if not user:
        user = User(name="Demo", email="demo@example.com")
        session.add(user)
        session.commit()
    return user

def simple_rule_reco(hrv, sleep, avg_hr, duration, soreness):
    """
    Very rough heuristic for fallback when the ML model isn't available.
    Returns a label 0=Rest,1=Light,2=Moderate,3=Hard.
    """
    if soreness >= 8 or hrv < 30:
        return 0
    if soreness >= 5 or hrv < 40 or sleep < 6:
        return 1
    if duration > 120 and avg_hr > 150:
        return 1
    # You can add more rules; by default moderate
    return 2

def compute_hrv_window_features(session, user_id, current_hrv):
    """
    Compute RMSSD & SDNN from a short window of recent HRV logs (including current value).
    If not enough history, fall back to 0.0 values.
    """
    # Fetch the 4 most recent prior HRV values for this user
    recent = (
        session.query(Log.hrv)
        .filter(Log.user_id == user_id, Log.hrv != None)
        .order_by(Log.timestamp.desc())
        .limit(4)
        .all()
    )
    values = [float(x[0]) for x in recent]
    values.insert(0, float(current_hrv))  # include today's value at front

    if len(values) < 2:
        return 0.0, 0.0

    arr = np.array(values, dtype=float)
    diffs = np.diff(arr)
    rmssd = float(np.sqrt(np.mean(diffs**2))) if diffs.size else 0.0
    sdnn = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return rmssd, sdnn

def parse_payload():
    """
    Accept JSON or form-encoded body, validate, and return numeric features.
    Raises ValueError on bad/missing inputs.
    """
    data = request.get_json(silent=True)
    if not data:
        data = request.form

    def need_float(name):
        v = data.get(name, None)
        if v is None or str(v).strip() == "":
            raise ValueError(f"Missing required field: {name}")
        try:
            return float(v)
        except Exception:
            raise ValueError(f"Invalid numeric value for {name}: {v}")

    hrv = need_float("hrv")
    sleep_hours = need_float("sleep_hours")
    avg_heart_rate = need_float("avg_heart_rate")
    training_duration = need_float("training_duration")
    perceived_soreness = need_float("perceived_soreness")

    # Clamp some reasonable ranges (optional safety)
    perceived_soreness = max(0.0, min(10.0, perceived_soreness))

    return hrv, sleep_hours, avg_heart_rate, training_duration, perceived_soreness


# --- Routes ------------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    session = Session()
    try:
        # 1) Parse inputs
        hrv, sleep_hours, avg_hr, duration, soreness = parse_payload()

        # 2) Ensure a user exists (demo mode)
        user = get_or_create_demo_user(session)

        # 3) Compute RMSSD/SDNN window features
        rmssd, sdnn = compute_hrv_window_features(session, user.id, hrv)

        # 4) Persist raw log with derived features
        log = Log(
            user_id=user.id,
            timestamp=datetime.utcnow(),
            hrv=float(hrv),
            sleep_hours=float(sleep_hours),
            avg_heart_rate=float(avg_hr),
            training_duration=float(duration),
            perceived_soreness=int(round(soreness)),
            RMSSD=rmssd,
            SDNN=sdnn,
        )
        session.add(log)
        session.commit()

        # 5) Build feature vector
        feat = [
            log.hrv,
            log.sleep_hours,
            log.avg_heart_rate,
            log.training_duration,
            float(log.perceived_soreness),
            float(log.RMSSD or 0.0),
            float(log.SDNN or 0.0),
        ]

        # 6) Predict (ML or fallback rule)
        if model is not None:
            pred_label = int(model.predict([feat])[0])
            try:
                proba = model.predict_proba([feat])
                confidence = float(np.max(proba))
            except Exception:
                confidence = 0.5
        else:
            pred_label = simple_rule_reco(hrv, sleep_hours, avg_hr, duration, soreness)
            confidence = 0.5

        # 7) Persist prediction
        prediction = Prediction(
            user_id=user.id,
            timestamp=datetime.utcnow(),
            predicted_load=pred_label,
            confidence=confidence,
        )
        session.add(prediction)
        session.commit()

        mapping = {0: "Rest", 1: "Light", 2: "Moderate", 3: "Hard"}
        return jsonify(
            {
                "recommended_load": mapping.get(pred_label, "Moderate"),
                "raw_label": pred_label,
                "confidence": round(confidence, 3),
                "prediction_id": prediction.id,
            }
        )

    except ValueError as ve:
        session.rollback()
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        session.rollback()
        return jsonify({"error": f"Internal error: {e}"}), 500
    finally:
        session.close()


@app.route("/feedback/<int:prediction_id>")
def feedback_form(prediction_id):
    return render_template("feedback.html", prediction_id=prediction_id)


@app.route("/submit_feedback", methods=["POST"])
def submit_feedback():
    session = Session()
    try:
        data = request.get_json(silent=True) or request.form
        if not data:
            return ("Missing body", 400)

        pid = data.get("prediction_id")
        fb = data.get("user_feedback")
        if pid is None or fb is None:
            return ("Missing required fields", 400)

        pred = session.query(Prediction).get(int(pid))
        if not pred:
            return ("Prediction not found", 404)

        pred.user_feedback = int(fb)  # 0 = Wrong, 1 = Correct
        session.commit()
        return ("", 204)
    except Exception as e:
        session.rollback()
        return (f"Error: {e}", 500)
    finally:
        session.close()


# --- Entrypoint ----------------------------------------------------------------------------

if __name__ == "__main__":
    # NOTE: For Flask 2.2.x you may need Werkzeug<3.0 (e.g., Werkzeug==2.3.7)
    # Install with:
    #   pip install "Flask==2.2.5" "Werkzeug==2.3.7" "Jinja2==3.1.4" "itsdangerous==2.1.2" "click==8.1.7"
    app.run(debug=True)
