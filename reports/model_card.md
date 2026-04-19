# Churn Prediction Model Card
## NexusLend Customer Churn Prediction Pipeline

---

## ⚠️  Ethical Warning

⚠️  ETHICAL ALERT: This model identifies financial strain patterns that correlate with protected characteristics (region, township status). ⚠️  NEVER use for automatic loan denial. Human review mandatory for all high-risk predictions. Monthly fairness audits required.

**⚠️  NEVER use for automatic loan denial**

---

## Performance

| Metric | Value |
|--------|-------|
| Overall Recall | 3.1% |
| Township Recall | 0.0% |
| Urban Avg Recall | 0.9% |
| Max Recall Disparity | 4.2% |
| Bias Threshold | 15% |

---

## Critical Limitations

⚠️  **DO NOT USE FOR**:
- Automatic loan denial decisions (human review mandatory)
- Customers with <3 months history (high uncertainty — model not validated)
- Regions with <50 training samples (unreliable regional benchmarks)

**Known failure modes**:
- Township customers with informal income may be over-flagged (income missingness ≠ no income)
- Load-shedding features become stale if Eskom schedule changes significantly
- Model degrades if regional economic conditions shift rapidly (retrain quarterly)

---

## Ethical Safeguards

- Human review required for high-strain customers (debt_to_income > 0.6)
- Monthly fairness audits mandated — alert if township recall drops >10% from baseline
- Model output is churn RISK score, not a creditworthiness determination
- Ethical constraints embedded in inference pipeline and cannot be bypassed

---

## Monitoring Plan

- Alert if township recall drops >10% from baseline (0.0%)
- Retrain quarterly with new economic indicators (load-shedding stages, inflation)
- Monthly PSI check on debt_to_income distribution
- Weekly review of circuit-breaker activation rate (target: <1%)

---

## Data Sources & Training Period

- Training data: Q1 2024 customer loan applications
- Geographic coverage: South Africa (8 regions including Township)
- Class balance: ~34% churn rate (balanced via class_weight parameter)

---

*Model card generated: 2026-04-19 | Version: 1.2*
