# Customer churn | Final evaluation
Abdullah · Evaluation & Report Lead

The model flagged 580 of 1,409 customers. It caught **298 of the 374 customers who churned** but also flagged 282 who stayed. A flag is a useful reason to check in, with too many false alarms to justify automatic discounts.

| Held-out measure | Result |
|---|---:|
| ROC-AUC | 0.8411 |
| Precision for churn | 51.38% |
| Recall for churn | 79.68% |
| F1 for churn | 0.6247 |
| Accuracy | 74.59% |

| Actual outcome | Predicted stay | Predicted churn |
|---|---:|---:|
| Stayed | 753 | 282 |
| Churned | 76 | 298 |

## How we tested
The team selected a balanced random forest with 400 trees, maximum depth 6, minimum leaf size 1 and seed 42 using five-fold stratified cross-validation on training data. Its mean validation ROC-AUC was 0.8464. The held-out AUC was 0.0053 lower. This small observed gap alone cannot establish future performance.

The original test files were excluded from Git. Repeating the stratified 80/20 split with seed 42 reproduced all 5,634 published training examples and labels in order. We scored the remaining rows once with the saved preprocessing and forest pipeline. We used churn probabilities for AUC and the default forest decision for class metrics. No refitting or threshold selection used the test set. We could not independently check prior use of these rows by others.

## Retention plan
Churn occurred in 26.54% of the sample and 51.38% of flagged accounts. Start with low-cost service check-ins. Randomly assign eligible flagged accounts to outreach or usual care and measure extra customers retained and net margin after contact and incentive costs. Keep general support available because the model missed 76 churners. Monitor precision and recall on newly labelled cohorts before expanding. This evaluation measures prediction, not how many customers an offer would save.
