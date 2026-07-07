# 💬 Customer Feedback Dashboard

A sentiment-analysis dashboard built with **TextBlob**, **Streamlit**, and **Plotly**.
Runs locally at `http://localhost:8501`.

---

## 📁 Project Structure

```
customer_feedback_dashboard/
│
├── app.py                  ← Main Streamlit application
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
│
└── data/
    └── feedback.csv        ← Sample customer feedback dataset (40 rows)
```

---

## 🚀 Step-by-Step Execution in VS Code

### Step 1 — Open the project folder in VS Code
```
File → Open Folder → select customer_feedback_dashboard/
```

### Step 2 — Open the integrated terminal
```
View → Terminal   (or press  Ctrl + ` )
```

### Step 3 — Create & activate a virtual environment
```bash
# Create venv
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS / Linux)
source venv/bin/activate
```

### Step 4 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 5 — Download TextBlob corpora (one-time)
```bash
python -m textblob.download_corpora
```

### Step 6 — Run the dashboard
```bash
streamlit run app.py
```

### Step 7 — Open in browser
Streamlit will print:
```
  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```
Open **http://localhost:8501** in your browser. 🎉

---

## 🛑 Stop the app
Press `Ctrl + C` in the terminal.

---

## ✨ Features

| Feature | Description |
|---|---|
| Sentiment Analysis | TextBlob polarity & subjectivity per review |
| KPI Cards | Total reviews, avg rating, avg polarity, positive %, negative % |
| Pie Chart | Sentiment distribution |
| Bar Chart | Rating distribution (1–5 stars) |
| Line Chart | Monthly sentiment trend over time |
| Scatter Plot | Polarity vs Subjectivity bubble chart |
| Stacked Bar | Sentiment breakdown per product |
| Horizontal Bar | Avg rating per product (color = polarity) |
| Heatmap | Rating frequency by category |
| Histogram | Polarity score distribution |
| Review Cards | Individual feedback with sentiment badges |
| Raw Data Table | Filterable & downloadable as CSV |
| Sidebar Filters | Category, product, rating range, sentiment, date range |

---

## 🧩 Tech Stack

- **Streamlit** — interactive web UI
- **TextBlob** — NLP sentiment analysis
- **Plotly Express / Graph Objects** — interactive charts
- **Pandas** — data manipulation
- **NumPy** — numerical operations
