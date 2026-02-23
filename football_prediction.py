import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
#  Football Match Outcome Prediction
#  Algorithm: Gradient Boosting Classifier
#  Author: github.com/Alimardan-ai
# ─────────────────────────────────────────────────────────────

print("=" * 60)
print("   Football Match Outcome Prediction System")
print("   Powered by Machine Learning")
print("=" * 60)
print()

np.random.seed(42)
N = 2000

def generate_football_dataset(n):
    data = []
    teams = ["Team_A","Team_B","Team_C","Team_D","Team_E",
             "Team_F","Team_G","Team_H","Team_I","Team_J"]
    for _ in range(n):
        home_team = np.random.choice(teams)
        away_team = np.random.choice([t for t in teams if t != home_team])
        home_strength = np.random.uniform(0.4, 1.0)
        away_strength = np.random.uniform(0.3, 0.9)
        row = {
            "home_form":           round(np.random.normal(home_strength * 12, 2), 1),
            "away_form":           round(np.random.normal(away_strength * 10, 2), 1),
            "home_goals_scored":   round(max(0, np.random.normal(home_strength * 2.2, 0.5)), 2),
            "away_goals_scored":   round(max(0, np.random.normal(away_strength * 1.8, 0.5)), 2),
            "home_goals_conceded": round(max(0, np.random.normal((1-home_strength)*1.5, 0.4)), 2),
            "away_goals_conceded": round(max(0, np.random.normal((1-away_strength)*2.0, 0.4)), 2),
            "home_shots_on_target":round(max(0, np.random.normal(home_strength * 6, 1.5)), 1),
            "away_shots_on_target":round(max(0, np.random.normal(away_strength * 5, 1.5)), 1),
            "home_possession":     round(min(75, max(25, np.random.normal(home_strength * 60, 8))), 1),
            "h2h_home_wins":       np.random.randint(0, 6),
            "home_league_pos":     np.random.randint(1, 21),
            "away_league_pos":     np.random.randint(1, 21),
            "home_injuries":       np.random.randint(0, 5),
            "away_injuries":       np.random.randint(0, 5),
        }
        score = (home_strength * 1.3) - (away_strength * 1.0) + np.random.normal(0, 0.3)
        if score > 0.25:   outcome = "Home Win"
        elif score < -0.15: outcome = "Away Win"
        else:               outcome = "Draw"
        row["outcome"] = outcome
        data.append(row)
    return pd.DataFrame(data)

print("[1/5] Generating match dataset...")
df = generate_football_dataset(N)
df.to_csv("football_dataset.csv", index=False)
outcomes = df["outcome"].value_counts()
print(f"      Total matches: {N}")
for outcome, count in outcomes.items():
    print(f"      {outcome}: {count} ({count/N*100:.1f}%)")
print()

print("[2/5] Preprocessing data...")
X = df.drop("outcome", axis=1)
y = df["outcome"]
le = LabelEncoder()
y_encoded = le.fit_transform(y)
imputer = SimpleImputer(strategy="median")
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
print(f"      Features: {len(X.columns)}")
print(f"      Classes: {list(le.classes_)}")
print()

print("[3/5] Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X_imputed, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
print(f"      Train: {len(X_train)} matches | Test: {len(X_test)} matches")
print()

print("[4/5] Training Gradient Boosting Classifier...")
model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
model.fit(X_train, y_train)
print("      Model trained successfully!")
print()

print("[5/5] Evaluating model...")
print()
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"      Accuracy: {accuracy*100:.1f}%")
print()
print("      Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

importances = pd.Series(model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)
print("      Top 5 Most Influential Features:")
for feat, score in importances.head(5).items():
    bar = "█" * int(score * 200)
    print(f"      {feat:<25} {bar} ({score:.3f})")

print()
print("=" * 60)
print("   Training complete!")
print("   Run: python3 predict_match.py  to predict a match")
print("=" * 60)
