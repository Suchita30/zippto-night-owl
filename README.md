# Zippto Night Owl – Data Analyst Project

## Project Overview

Zippto Night Owl is a data analytics project that investigates whether late-night grocery orders are profitable or causing losses for the business.

The analysis compares night orders (12 AM to 4 AM) with daytime orders and evaluates customer behaviour, delivery performance, refunds, and contribution margin.

## Business Questions

The project answers 12 business questions covering:

- Cleaned delivered orders
- City-wise net GMV
- Night order share and average order value
- On-time delivery performance
- Contribution margin per order
- City-wise night profitability
- Night customer repeat rate
- Refund rates
- Data quality and duplicate records
- Free-delivery experiment results

## Tools and Technologies

- Python
- Pandas and NumPy
- Streamlit
- Plotly
- Jupyter Notebook

## Dashboard

The interactive dashboard contains four sections:

1. Night vs Day
2. City Economics
3. Customers & Experiment
4. Data Quality & Answers

## Key Findings

- Night orders account for 16.89% of delivered orders since launch.
- Day contribution margin is ₹97.17 per order.
- Night contribution margin is -₹22.78 per order.
- Night customer repeat rate is 85.72%.
- Free-delivery experiment group showed a 14.85% lift in night orders per assigned user.

## How to Run the Dashboard

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
python -m streamlit run app.py
```

## Project Files

The repository includes the dashboard application, datasets, analysis notebook, cost files, final answers, and CFO memo.

## Conclusion

The analysis indicates that late-night orders show strong repeat customer behaviour, but currently have negative contribution margin. Zippto should investigate city-level costs and improve night-order economics before expanding the service.
