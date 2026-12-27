# Four-minute live demonstration

Record after both public links work. Use the two IBM sample accounts. Hide personal tabs and credentials, enlarge browser text, and open the app, API docs, model report and MLflow evidence before starting.

| Time | Shot | Action |
|---|---|---|
| 0:00–0:25 | Public application | Show the address and the three tabs. |
| 0:25–1:10 | Customer | Load 9945-PSVIP and assess. Repeat for 2325-NBPZG. Point to both thresholds. |
| 1:10–1:55 | Portfolio | Download and upload sample.csv, score, sort, filter to Medium and export. Open both rows. |
| 1:55–2:25 | Churn drivers | Hover over tenure and contract. Change ten bars to five. |
| 2:25–3:00 | Public FastAPI docs | Run GET /health. Expand both POST schemas and explain validation. |
| 3:00–3:40 | MLflow and model report | Show six runs, validation selection, the confusion matrix and curves. |
| 3:40–4:00 | Case study | Close with one measurable retention trial. |

## Suggested narration

**Opening.** About one in four customers in this IBM telecom sample left. If a retention team has time for only a few calls, where should it start? I built Retention Workspace to assess one account during a conversation or prioritize an entire list.

**Customer.** The first customer has a two-year contract and 25 months of tenure. The model returns 1.47%, Low and No. Now I will load a customer with three months of tenure and a monthly contract. The score is 72.35%, Medium and Yes. The two labels answer different questions. Yes means the score reached the outreach cutoff of 56.06%. High starts at 78.03% and gives the team a way to prioritize calls. Those numbers come from the saved settings. The score is an estimate, and we have not tested its calibration on future customers.

**Portfolio.** Here is the same pair as a CSV. The app checks the column names and each row against the API schema. It sends the required fields in one batch request and keeps customer IDs in the interface. Sorting puts the higher score first. Filtering to Medium shows only one customer. When I download the complete results, both IDs remain in their original order. That lets an analyst match predictions back to the customer list.

**Drivers.** These bars show overall model reliance. I shuffled one input at a time on the validation set and measured how much average precision fell over five repeats. Tenure and contract had the largest drops. This does not establish why either person might leave.

**API.** This is the live health check. Both prediction endpoints validate incoming data with Pydantic and call the same saved pipeline. A negative tenure would trigger a 422 response. The API records input fields, predictions, time and latency, so I am using sample accounts only.

**Evidence.** I held back 15% of the data for final evaluation. I compared three class-weighted model families with initial and tuned runs. Tuned XGBoost had the highest validation average precision. I chose the cutoff on validation F1. On the test set it found 203 of 281 churners and generated 161 false alarms. Random forest had higher test average precision, but changing the winner after looking at the test results would bias model selection.

**Close.** I would test an early check-in call against usual service and compare 90-day retention and cost per additional customer retained. That would show whether acting on these scores helps customers stay.

After recording, check the duration is 3–5 minutes, the audio is clear, the addresses and scores are readable, and the video link works while signed out.
