# Which accounts should a retention team contact first?

**Telecom customer churn · Individual case study**

The IBM sample contains 1,869 churners among 7,043 customers. A retention team with limited calling capacity needs a way to prioritize accounts and understand the model’s overall patterns.

## A working shortlist

We compared three class-weighted models and selected tuned XGBoost by validation average precision. An analyst can enter one account or upload a customer list. The app returns a score, a risk band and a Yes or No decision. The exported list retains each customer ID. A separate chart shows which fields most influence the model across accounts.

On 1,057 held-out accounts, the selected XGBoost model flagged 364. Of those, 203 churned and 161 stayed. It missed 78 churners. The team could therefore review about a third of the test population and reach 72.24% of churners. The study did not measure whether outreach prevents churn.

## Three retention trials

1. **Offer an early check-in.** Customers who churned had a median tenure of 10 months versus 38 for those who stayed. Test an onboarding call during the first billing cycle and track 90-day retention.
2. **Review contract options.** In training, 42.86% of month-to-month customers churned versus 3.02% on two-year contracts. Offer a voluntary plan comparison and measure retention after accounting for discounts.
3. **Investigate bill concerns.** Median monthly charges were $80 for churners and $64.45 for customers who stayed. Test a bill review and track complaint resolution and retained margin.

Randomly assign eligible customers to outreach or usual service for each trial. Compare outcomes by group before expanding. Keep discounts subject to human review.

Source: IBM Telco Customer Churn sample, training EDA and held-out model evaluation.
