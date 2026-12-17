# Slim Python base; CPU only (see requirements.txt for the PyTorch CPU-only index trick below).
FROM python:3.12-slim

WORKDIR /app

# XGBoost's current Linux wheels already bundle the OpenMP runtime, so apt-get install -y
# libgomp1 is NOT required here. (It is only needed for very old XGBoost wheels, or on macOS,
# where it is installed separately with `brew install libomp` -- see the Part A dependency table.)

# Copy and install dependencies FIRST, so this layer is cached by Docker and is only rebuilt
# when requirements.txt itself changes, not every time the application code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now copy the rest of the application code.
COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
