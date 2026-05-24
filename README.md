
# 🛡️ AI Crime Pattern Analyzer — Pakistan

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-darkgreen?style=for-the-badge)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-orange?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Operational-brightgreen?style=for-the-badge)

An advanced **AI-powered Crime Analysis & Visualization Dashboard** designed for analyzing crime patterns across Pakistani cities using **Machine Learning**, **Data Visualization**, and a professional **Dark UI Dashboard**.

---

# 🚀 Features

## 📊 Interactive Dashboard
- Real-time crime statistics
- Dynamic charts & visual analytics
- Crime hotspot visualization
- Case status monitoring
- Alerts & incidents tracking

## 🤖 AI Crime Prediction
- Uses **Random Forest Machine Learning Model**
- Predicts:
  - Crime risk level
  - Crime trends
  - High-risk zones

## 🗺️ Area Risk Classification
- Cities classified into:
  - 🔴 HIGH Risk
  - 🟡 MEDIUM Risk
  - 🟢 LOW Risk

## 📈 Visualization System
- Crime Trend Analysis
- Crime Type Distribution
- Time-based Crime Charts
- Heatmaps & Hotspot Mapping

## 📂 CSV Dataset Integration
- Upload your own dataset
- Automatic dashboard population
- Live analytics generation

---

# 🖼️ Project Preview

## 📌 Dashboard UI

![Dashboard](img/dashboard.png)

---

## 📌 Area Risk Classification

![Risk Classification](img/city_risk.png)

---

# 🧠 Machine Learning Model

The project uses:

```python
from sklearn.ensemble import RandomForestRegressor
```

### Model Workflow
1. Data Cleaning
2. Label Encoding
3. Feature Engineering
4. Train/Test Split
5. Model Training
6. Prediction & Evaluation

---

# 📚 Libraries Used

```python
import pandas as pd
import numpy as np
import pickle, os, warnings

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    mean_squared_error
)
```

---

# 🏗️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core Programming |
| Tkinter | GUI Development |
| Pandas | Data Handling |
| NumPy | Numerical Processing |
| Matplotlib | Charts & Graphs |
| Seaborn | Data Visualization |
| Scikit-learn | Machine Learning |

---

# 📂 Project Structure

```bash
AI-Crime-Pattern-Analyzer/
│
├── crime_gui.py
├── pakistan_crime_dataset.csv
├── README.md
├── crime_model.pkl
├── crime_report.csv
│
├── img/
│   └── dashboard.png
│   └── city_risk.png
│   └── chart.png

```

---

# ⚙️ Installation

## 1️⃣ Clone Repository

```bash
git clone https://github.com/amoiz2004/Crime-Pattern-Analyzer.git
cd Crime-Pattern-Analyzer
```

---

## 2️⃣ Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## 3️⃣ Run Application

```bash
python crime_gui.py
```

---

# 📊 Dataset Format Example

| Province | Offence_Type | Month | Crime_Count | Risk_Zone_Label |
|---|---|---|---|---|
| Karachi | Theft | 4 | 320 | High |
| Lahore | Fraud | 7 | 180 | Medium |
| Islamabad | Burglary | 10 | 75 | Low |

---

# 🔍 AI Prediction Logic

The system analyzes:
- Population Density
- Poverty Rate
- Literacy Rate
- Crime Frequency
- Unemployment Rate
- Number of Police Stations
- Seasonal/Event Factors

Then predicts:
- Risk Zones
- Crime Growth Trends
- Crime Probability

---

# 📈 Evaluation Metrics

```python
mean_absolute_error()
r2_score()
mean_squared_error()
```

---

# 🔐 Future Improvements

- Live Crime API Integration
- Real-Time Map Tracking
- Deep Learning Prediction Models
- Facial Recognition Integration
- Multi-language Support
- Web-based Dashboard Version

---

# 👨‍💻 Developer

### Moiz — Strategic & Mastermind

Focused on:
- AI Systems
- Crime Analytics
- Data Visualization
- Predictive Intelligence
- Cyber & Strategic Systems

---

# ⭐ Support

If you like this project:

⭐ Star the repository  
🍴 Fork the project  
📢 Share with others

---

# 📜 License

This project is for educational and research purposes.
