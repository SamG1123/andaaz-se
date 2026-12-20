# The Andaaz Se worker, for AWS Fargate: one container per uploaded video.
#   docker build -t andaaz-se-worker .
#   docker run --rm -e AWS_REGION=us-east-1 andaaz-se-worker python scripts/worker.py --bucket B --key uploads/<id>.mp4
FROM mwader/static-ffmpeg:7.1 AS ffmpeg

FROM python:3.12-slim-bookworm
# Chrome's headless-only build prints the cookbook PDFs; Lohit Devanagari and Liberation are small fonts for Hindi and English.
RUN apt-get update \
 && apt-get install -y --no-install-recommends chromium-headless-shell fonts-lohit-deva fonts-liberation ca-certificates \
    libegl1 libgles2 \
 && rm -rf /var/lib/apt/lists/* /usr/share/doc /usr/share/man
COPY --from=ffmpeg /ffmpeg /usr/local/bin/

WORKDIR /app
COPY requirements-aws.txt .
RUN pip install --no-cache-dir -r requirements-aws.txt \
 && pip install --no-cache-dir --no-deps "mediapipe>=0.10.30" \
 && python -c "import mediapipe, cv2, strands, boto3; print('imports ok')"

COPY models/hand_landmarker.task models/
COPY scripts/ scripts/
COPY examples/ examples/
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/scripts ANDAAZ_BROWSER=/usr/bin/chromium-headless-shell ANDAAZ_NO_SANDBOX=1
CMD ["python", "scripts/worker.py", "--help"]
