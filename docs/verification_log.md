
## tests/api_checks.py

```
Both saved pipelines start with the 'features' step (build_features): OK
GET /, /health, /info: 200 OK
row 0: API ETA = 50.087515 (offline 50.087515, diff 0.00e+00); API cancel_probability = 0.020908 (offline 0.020908, diff 0.00e+00), flag = False
row 1: API ETA = 59.002052 (offline 59.002052, diff 0.00e+00); API cancel_probability = 0.231929 (offline 0.231929, diff 0.00e+00), flag = True
row 2: API ETA = 57.539040 (offline 57.539040, diff 0.00e+00); API cancel_probability = 0.009272 (offline 0.009272, diff 0.00e+00), flag = False
row 3: API ETA = 37.370481 (offline 37.370481, diff 0.00e+00); API cancel_probability = 0.007839 (offline 0.007839, diff 6.94e-18), flag = False
row 4: API ETA = 58.132096 (offline 58.132096, diff 0.00e+00); API cancel_probability = 0.545212 (offline 0.545212, diff 0.00e+00), flag = True
POST /predict/eta with items=0: 422 (expected 422): OK
POST /predict/eta with weather missing: 422 (expected 422): OK
POST /support/ask with an injection attempt: refused = True (expected True): OK

ALL CHECKS PASSED
```
