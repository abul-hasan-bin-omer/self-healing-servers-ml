# Self-Healing Servers: Predict, Diagnose, Fix

A machine learning project that predicts which servers will fail in the next 24 hours, diagnoses the likely cause, and triggers the matching fix automatically. Low-confidence cases are escalated to a human. Fixes are simulated, and no real server is touched.

## How it works
1. **Watcher:** a logistic regression model scores each server's risk of failing in the next 24 hours, using rolling averages and trends of CPU, memory, disk, response time and errors.
2. **Diagnostician:** a random forest identifies the likely cause (memory leak, CPU overload, disk full, error storm, or sudden failure) and its confidence.
3. **Healer:** a rule engine maps each cause to a fix and only acts automatically when risk is at least 0.9 and diagnosis confidence is at least 0.6. Otherwise it escalates to a human.

## Key results
- Rolling-average and trend features raised the random forest's AUC from about 0.74 to about 0.87. Logistic regression performed best, with an AUC of about 0.89.
- The diagnostician reached about 91% accuracy, with about 100% accuracy when its confidence was 0.7 or higher.
- Alert threshold 0.9 balanced catching failures (about 51% recall) against alert fatigue (about 0.8 alert-hours per server per day).
- In a replay of the held-out period, the self-healing system prevented about **8.7 of 14** failures on average, against about **6.0** if humans handled every alert, under the stated assumptions.

![Alert threshold trade-off](threshold_tradeoff.png)
![Failures prevented](simulation_results.png)
![Failure fingerprints](failure_fingerprints.png)

## Assumptions and limits
- The data is **synthetic**, generated for practice. Each failure type has a built-in pattern, and about a quarter of failures are sudden with no warning.
- Fixes are **simulated**. The simulation assumes a correct automatic fix works 80% of the time, a human prevents a failure 50% of the time, and each failure causes 4 hours of downtime. Results depend on these assumptions.
- The test period has only **14 failure events**, so results are rough. The simulated range was about 6 to 11 prevented.
- The test period had no disk failures, so the disk rule could not be properly evaluated.
- Sudden failures are not predictable from these readings and are missed.

## Method
Synthetic hourly data for 20 servers over 75 days, feature engineering per server, time-based train/test split (train on the past, test on the future), model comparison, threshold tuning, and an event-level simulation.

## Tools
Python, pandas, scikit-learn, matplotlib
