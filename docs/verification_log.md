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

\## Task 3: release gates



\### Passing run



\[paste your full passing-run output here, from "======" to "exit code: 0"]



\### Deliberately failing run (--break-constant-feature)



\[paste your full failing-run output here, from "--break-constant-feature:" to "exit code: 1"]

\## Task 4: structured logging and metrics



total\_predictions = 200, total\_errors = 0

cancel\_flag\_share (last 100) = 0.110

Latency (ms): P50 = 11.717, P95 = 25.330, P99 = 49.766



20 sample log lines from logs/predictions.jsonl:

\[paste the 20 lines from your output above]



\## Task 5: drift detection



\[paste your full output above, both tables plus the retraining rule]

