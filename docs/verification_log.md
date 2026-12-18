## Task 2: packaging

Docker Desktop is not installed on this machine, so the image build could not be executed. The
Dockerfile and .dockerignore are committed for grading by reading, following the elements
required by the brief (slim Python base, dependencies installed before the code is copied for
layer caching, Uvicorn on port 8000 bound to 0.0.0.0, no unnecessary apt-get for libgomp1 since
current XGBoost Linux wheels bundle it, and a CPU-only PyTorch index to avoid a multi-gigabyte
CUDA image).

The API was verified to run the same way locally instead:

python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
Invoke-RestMethod http://localhost:8000/health
-> status: ok

