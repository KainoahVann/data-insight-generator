import io
import os

from flask import Flask, jsonify, render_template, request, send_file

from ai_client import generate_report
from analysis import analyze_csv
from config import DEBUG_MODE, MAX_UPLOAD_BYTES, PORT
from prompts import build_prompt



app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


# Routes 

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    if not file.filename.endswith(".csv"):
        return jsonify({"error": "Only CSV files are supported"}), 400

    try:
        import pandas as pd
        df = pd.read_csv(file)
    except Exception as exc:
        return jsonify({"error": f"Could not read CSV: {exc}"}), 400

    if df.empty:
        return jsonify({"error": "The uploaded CSV is empty"}), 400

    stats  = analyze_csv(df)
    prompt = build_prompt(stats, file.filename)
    report = generate_report(prompt)

    return jsonify({
        "filename": file.filename,
        "stats":    stats,
        "report":   report,
    })


@app.route("/download", methods=["POST"])
def download():
    data        = request.json or {}
    report_text = data.get("report", "")
    filename    = data.get("filename", "dataset")

    buffer = io.BytesIO(report_text.encode("utf-8"))

    return send_file(
        buffer,
        mimetype="text/plain",
        as_attachment=True,
        download_name=filename.replace(".csv", "") + "_insight_report.txt",
    )


# Entry point

if __name__ == "__main__":
    if not os.environ.get("GROQ_API_KEY"):
        print("\n⚠  GROQ_API_KEY is not set!")
        print("   Run: export GROQ_API_KEY='your_key_here'")
        print("   Then restart this script.\n")

    app.run(debug=DEBUG_MODE, port=PORT)