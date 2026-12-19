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





======================================================================

GATE 1: data quality

&#x20; PASS: no missing values after imputation

&#x20; PASS: feature count 30 matches the expected 30

&#x20; PASS: no constant feature

&#x20; PASS: minority-class share 6.564% is at least 5%

======================================================================

GATE 2: model quality

&#x20; PASS: ETA test RMSE reduction 62.2% meets the required 30% (RMSE 5.577 vs baseline 14.750)

&#x20; PASS: cancel-risk predicted probabilities contain no NaN

&#x20; PASS: cancel-risk PR-AUC 0.3351 is at least twice the positive rate 0.1313

======================================================================

GATE 3: output sanity

&#x20; PASS: cancel-risk labels are only 0 or 1

&#x20; PASS: all ETA predictions are positive

======================================================================

OVERALL: PASS

The 5 percent minority-share threshold in gate 1 is a configurable parameter (MIN\_MINORITY\_SHARE = 0.05) rather than a fixed constant, because some target events (such as fraud or rare equipment failure) are naturally rarer than 5 percent of all cases, and a fixed floor would make the gate fail on perfectly healthy data for those targets.

(.venv312) PS C:\\Users\\ASUS\\OneDrive\\Documents\\GitHub\\-masai-capstone-project-zomato-> echo "exit code: $LASTEXITCODE"python mlops/pipeline\_gates.py --break-constant-feature

exit code: 0

python

mlops/pipeline\_gates.py

\--break-constant-feature

(.venv312) PS C:\\Users\\ASUS\\OneDrive\\Documents\\GitHub\\-masai-capstone-project-zomato-> echo "exit code: $LASTEXITCODE"

exit code: 0

\## Task 4: structured logging and metrics



total\_predictions = 200, total\_errors = 0

cancel\_flag\_share (last 100) = 0.110

Latency (ms): P50 = 11.717, P95 = 25.330, P99 = 49.766



20 sample log lines from logs/predictions.jsonl:

\[paste the 20 lines from your output above]



\## Task 5: drift detection

(a) Reference (data/train.csv) vs unshifted data/test.csv

feature                   bins   KS stat      KS p      PSI  flag

items                        6    0.0080    0.9996   0.0007  no drift

order\_value\_inr             10    0.0133    0.8861   0.0017  no drift

distance\_km                 10    0.0142    0.8471   0.0031  no drift

rider\_load                   5    0.0048         1   0.0009  no drift

prep\_time\_min               10    0.0144    0.8324   0.0030  no drift   \[not a reference model feature (excluded by the Part B leakage register); monitored as a data input only]

promo\_used                   1    0.0080    0.9996   0.0000  no drift

weather (4 categories)       4       n/a       n/a   0.0007  no drift   \[categorical: PSI only, no KS test]

Shifted set: distance\_km +4 for all 2392 rows; relabelled 414 rows to heavy\_rain (from 184 to 598, exactly 25.0% of rows).



(b) Reference (data/train.csv) vs SHIFTED test set

feature                   bins   KS stat      KS p      PSI  flag

items                        6    0.0080    0.9996   0.0007  no drift

order\_value\_inr             10    0.0133    0.8861   0.0017  no drift

distance\_km                 10    0.6178 3.409e-321   4.8945  significant drift

rider\_load                   5    0.0048         1   0.0009  no drift

prep\_time\_min               10    0.0144    0.8324   0.0030  no drift   \[not a reference model feature (excluded by the Part B leakage register); monitored as a data input only]

promo\_used                   1    0.0080    0.9996   0.0000  no drift

weather (4 categories)       4       n/a       n/a   0.2326  significant drift   \[categorical: PSI only, no KS test]



distance\_km PSI: unshifted = 0.0031 (no drift), shifted = 4.8945 (significant drift)



Retraining rule: if any monitored feature's PSI rises above 0.2 (significant drift) on two consecutive scheduled checks, trigger a retraining run on the most recent labelled data; if only one check shows it, log a warning and recheck at the next scheduled interval before acting, since a single PSI spike can be noise rather than a lasting shift.



\[paste your full output above, both tables plus the retraining rule]

\## Task 6: Responsible AI

city              n  sel.rate     TPR     FPR  precision

Bengaluru       518    0.1795  0.5152  0.1567     0.1828

Delhi           450    0.1489  0.5600  0.1247     0.2090

Hyderabad       426    0.1761  0.6552  0.1411     0.2533

Mumbai          525    0.2210  0.6552  0.1956     0.1638

Pune            473    0.1670  0.5854  0.1273     0.3038



Demographic parity difference (max - min selection rate): 0.0721

Equal-opportunity difference (max - min TPR): 0.1400

Selection ratio (min / max selection rate): 0.6739 (FLAGGED: below 0.80)

\[0.00, 0.10)  no action                        820.2 per 1,000 orders   expected cost if left unflagged: about 3210.7 INR per 1,000 orders in missed cancellations

\[0.10, 0.30)  proactive confirmation message   144.6 per 1,000 orders   a message costs about 15 INR each if the order was not actually going to cancel

\[0.30, 1.01)  human support call                35.1 per 1,000 orders   a call is more costly per order than a message, reserved for the highest-risk band





