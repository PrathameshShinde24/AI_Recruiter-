# Self-contained reproduction image for the ranking step.
# The spec (Section 10.5) accepts a `docker run` recipe in place of a hosted
# sandbox, and Stage-3 reproduction runs inside a CPU-only container like this.
#
#   docker build -t redrob-ranker .
#   docker run --rm -v "$PWD:/data" redrob-ranker \
#       python rank.py --candidates /data/candidates.jsonl --out /data/submission.csv
#
# CPU-only, offline at ranking time (no network calls in rank.py).

FROM python:3.11-slim

WORKDIR /app

# Install only the core ranking dependencies (keeps the image small and the
# ranking step offline). app.py's extras (streamlit/pandas) are not needed here.
COPY requirements.txt .
RUN pip install --no-cache-dir numpy>=1.24 scikit-learn>=1.3 PyYAML>=6.0

COPY src/ ./src/
COPY rank.py evaluate.py explain.py ./

# Default: show usage. Override the command to produce a submission (see header).
CMD ["python", "rank.py", "--help"]
