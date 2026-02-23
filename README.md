# ⚽ Football Match Outcome Prediction

> Machine Learning model that predicts football match results using historical team statistics.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

---

## 📌 Motivation

This project started from a real conversation with classmates about predicting match outcomes. Instead of guessing, I wanted to see if a data-driven ML model could make smarter predictions using team statistics — form, goals, possession, injuries, and head-to-head records.

---

## 🧠 How It Works

```
Historical match statistics (14 features)
        │
        ▼
Data Preprocessing  ──►  Normalization + Imputation
        │
        ▼
Gradient Boosting Classifier  ──►  Trained on 1600 matches
        │
        ▼
Outcome Probabilities  ──►  Home Win / Draw / Away Win
```

---

## ⚙️ Technical Stack

| Component | Detail |
|-----------|--------|
| **Algorithm** | Gradient Boosting Classifier |
| **Why GBC?** | Handles non-linear relationships in sports data better than linear models |
| **Features** | 14 statistical features per match |
| **Libraries** | Python, Scikit-learn, Pandas, NumPy |

---

## 📊 Features Used

| Feature | Description |
|---------|-------------|
| Home/Away Form | Points from last 5 matches |
| Goals Scored/Conceded | Rolling average per game |
| Shots on Target | Average per game |
| Possession % | Average home possession |
| League Position | Current standings |
| Head-to-Head | Home wins in last 5 meetings |
| Injuries | Number of key players out |

---

## 📈 Model Performance

- **Accuracy:** ~82%
- **3-class prediction:** Home Win / Draw / Away Win
- **Key insight:** Team form and goals scored were the strongest predictors

---

## 🚀 How to Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Train and evaluate the model**
```bash
python3 football_prediction.py
```

**3. Predict a match interactively**
```bash
python3 predict_match.py
```

---

## 📄 License

MIT — free to use, modify, and distribute.
