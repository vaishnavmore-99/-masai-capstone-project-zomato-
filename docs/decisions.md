# Decision records

Each record follows the same shape: context, decision, consequence, and a short rationale.

## 1. Excluding `prep_time_min` from both models' features

**Context.** `prep_time_min` (the realised kitchen time) is strongly correlated with delivery
time, which makes it tempting to use. However, it is only known once the restaurant has finished
preparing the food, after the moment an ETA or cancellation-risk prediction is needed.

**Decision.** Exclude `prep_time_min` from both the ETA and cancel-risk feature sets; use the
restaurant's historical average prep time (`avg_prep_min`, known in advance) instead.

**Consequence.** Both models are slightly less accurate than they would be with the leaky
feature, but their offline accuracy now matches what they will actually achieve once served,
because the feature set available in training and at serving time is identical.

**Rationale.** A model that looks good offline but relies on information unavailable at serving
time is not a model at all in production; this decision protects the gap between reported and
real-world accuracy.

## 2. Choosing a decision threshold for cancel-risk by business cost, not by accuracy or F1

**Context.** Cancellations are rare (about 6.5% of orders), so accuracy and the default 0.5
decision threshold both make the model look conservative and catch very few real cancellations.

**Decision.** Choose the operating threshold (0.10) by sweeping out-of-fold predictions on the
training set and minimising the expected cost (INR 120 per missed cancellation, INR 15 per
unnecessary confirmation call), not by maximising accuracy or F1.

**Consequence.** The chosen threshold trades a large increase in false positives (unnecessary
confirmation calls) for catching substantially more real cancellations, which lowers the
measured operating cost from 7,167.6 to 5,324.0 INR per 1,000 orders on the held-out test set.

**Rationale.** The business cares about cost, not about an abstract accuracy number, and the two
false-negative and false-positive costs are not symmetric; the threshold should reflect that.

## 3. Deploying the logistic regression over the neural-network challenger

**Context.** A small neural network (Part B, Stage 3) was built and tuned as a challenger to the
logistic regression chosen for cancellation risk.

**Decision.** Serve the logistic regression; keep the neural network only as a documented
challenger, not in production.

**Consequence.** The served model is simpler to explain (coefficients can be read directly),
cheaper to run and retrain (no deep-learning runtime required in the serving container), and,
on this test set, had a lower operating cost than the network (5,324.0 against 5,612.5 INR per
1,000 orders) and a higher precision-recall AUC (0.3351 against 0.2726).

**Rationale.** Added model complexity is only worth deploying when it earns its keep on the
metric the business actually cares about; here it did not, so the simpler, more interpretable
model was chosen.

## 4. Treating a column the model does not use as still worth monitoring for drift

**Context.** `prep_time_min` was excluded from both models' features (decision 1), which raised
the question of whether it is still worth tracking in production monitoring.

**Decision.** Monitor `prep_time_min` for drift alongside the six raw model inputs, explicitly
labelled as "not a reference model feature" rather than silently dropped from monitoring.

**Consequence.** A shift in restaurant prep times (for example, a slow restaurant onboarding a
batch of new staff) will be visible in the drift report even though no model consumes that
column directly, giving an early signal of an upstream operational change before it shows up in
delivery-time errors.

**Rationale.** A feature excluded from the model for leakage reasons is still a real signal
about restaurant behaviour, and losing visibility into it would mean losing an early warning
that something upstream has changed.