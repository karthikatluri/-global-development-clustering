# 🌍 Global Development Clustering — Streamlit App

An interactive web app to cluster countries by development indicators using
**K-Means** and **Agglomerative Hierarchical Clustering**.

---

## 📁 Project Structure

```
global_clustering_app/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 🚀 Running Locally

### 1. Clone / copy the project files

```bash
git clone <your-repo-url>
cd global_clustering_app
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

---

## 📊 Dataset Format

Upload an **Excel (.xlsx / .xls)** or **CSV (.csv)** file with:

- A `Country` column (string)
- One or more numeric development indicator columns (e.g. BirthRate, CO2, GNI, LifeExpectancy …)

Dollar signs (`$`), commas (`,`), and percent signs (`%`) in numeric columns
are stripped automatically.

> The original notebook used `World_development_mesurement.xlsx`.
> You can use that file directly.

---

## ☁️ Deploying to Streamlit Community Cloud (Free)

1. Push this folder to a **public GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in.
3. Click **New app** → select your repo, branch, and set **Main file path** to `app.py`.
4. Click **Deploy**. Done — your app gets a public URL instantly.

---

## ☁️ Deploying to Other Platforms

### Render
1. Create a new **Web Service** pointing to your GitHub repo.
2. Set **Build Command**: `pip install -r requirements.txt`
3. Set **Start Command**: `streamlit run app.py --server.port $PORT --server.headless true`

### Railway
1. Connect your GitHub repo.
2. Add a `Procfile`:
   ```
   web: streamlit run app.py --server.port $PORT --server.headless true
   ```

### Docker (optional)

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.headless=true"]
```

```bash
docker build -t global-clustering .
docker run -p 8501:8501 global-clustering
```

---

## 🔧 App Features

| Tab | What it shows |
|-----|---------------|
| **EDA** | Data preview, descriptive stats, correlation heatmap, feature distributions |
| **K-Means** | Elbow curve, PCA scatter, cluster summary table, country–cluster assignment |
| **Agglomerative** | PCA scatter, cluster summary, country–cluster assignment |
| **Comparison** | Side-by-side silhouette scores, bar chart, dual PCA plots, CSV download |

All clustering parameters (number of clusters, linkage method) are adjustable
from the sidebar in real time.

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Web app framework |
| `pandas` | Data loading & cleaning |
| `numpy` | Numerical operations |
| `matplotlib` / `seaborn` | Visualizations |
| `scikit-learn` | Scaling, KMeans, Agglomerative, PCA, Silhouette Score |
| `openpyxl` / `xlrd` | Excel file reading |
