# Commerce Profitability Studio

A Streamlit management dashboard for diagnosing order contribution, comparing operating scenarios, and exploring bounded profit or margin goals. The application has no dependency on the original local dataset: users upload a CSV at runtime.

## Local setup

Use Python 3.15. Create and use the project environment explicitly:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

On macOS or Linux, replace the commands with:

```bash
python3.15 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## CSV format

The uploaded file can have any filename. Required fields are:

- A sales amount: `Net_Sales`, `Revenue`, or `Sales`; alternatively provide `Gross_Sales` with optional `Discount_Pct`.
- Product cost: a total product cost/COGS field, or `Unit_Cost` and `Units`.

Optional fields enable more diagnostics: a return indicator, return-handling cost, delivery cost, order date, rating, promised and actual delivery time, and category, product, campaign, city, or channel. Common punctuation and capitalization differences in headers are accepted. Missing delivery and return-handling costs default to zero and are disclosed in the dashboard.

## Financial definitions

- Net sales are after discounts. Discounts are not subtracted twice.
- Retained revenue is net sales for non-returned rows. Sales are reversed for returned rows.
- Contribution profit is retained revenue minus product cost, delivery cost, and return-handling cost for returned rows. Product and delivery costs remain on a returned order, consistent with the supplied dataset's row-level reconciliation.
- Contribution margin is contribution profit divided by retained revenue. It is undefined when retained revenue is zero.
- Overheads, taxes, and financing costs are not inferred. If a cost category is absent, the dashboard treats it as zero and discloses that assumption.

## Upload handling and privacy

Uploads are parsed in memory during the current Streamlit session. The app does not write uploads or derived rows to disk, use a shared data cache, or call an external analytics service. Removing or replacing the upload reruns the app without retaining the prior prepared dataset in application state. Do not upload confidential or personal data to this public classroom application.

## Scenarios and goal seeking

The what-if controls model price uplift, discount reduction, delivery-cost savings, and avoided returns. They assume volume and costs remain unchanged except for the selected levers. Prevented returns retain the affected rows' net sales and avoid return-handling cost; product and delivery costs remain. The controls combine within one contribution equation to avoid double-counting. These are estimates, not causal claims or guaranteed outcomes.

Goal seeking searches 11 values from zero to the cap for each control and ranks feasible combinations by the sum of each control's share of its cap. A target beyond the maximum permitted profit is called unattainable only when inputs are non-negative and monotonicity holds. A failed grid search for other targets is explicitly not presented as proof of continuous infeasibility.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository without including input datasets.
2. In Streamlit Community Cloud, create an app from that repository and set the entry point to `app.py`.
3. Select Python **3.15** in the app's deployment settings. The app uses only the pinned packages in `requirements.txt`; it needs no API keys or secrets.

Community Cloud's Python version is selected in its app settings; `requirements.txt` pins the Python dependencies. The `.python-version` file records the intended major/minor version for other deployment tooling.
