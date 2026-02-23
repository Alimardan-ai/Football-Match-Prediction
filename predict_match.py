import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")

# Retrain quickly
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
        if score > 0.25:    row["outcome"] = "Home Win"
        elif score < -0.15: row["outcome"] = "Away Win"
        else:               row["outcome"] = "Draw"
        data.append(row)
    return pd.DataFrame(data)

df = generate_football_dataset(N)
X = df.drop("outcome", axis=1)
y = df["outcome"]
le = LabelEncoder()
y_encoded = le.fit_transform(y)
imputer = SimpleImputer(strategy="median")
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
model.fit(X_train, y_train)


def ask_float(question, low, high):
    while True:
        try:
            val = float(input(f"  {question} ({low}-{high}): ").strip())
            if low <= val <= high:
                return val
            print(f"  Please enter a number between {low} and {high}")
        except ValueError:
            print("  Please enter a number")

def ask_int(question, low, high):
    while True:
        try:
            val = int(input(f"  {question} ({low}-{high}): ").strip())
            if low <= val <= high:
                return val
            print(f"  Please enter a number between {low} and {high}")
        except ValueError:
            print("  Please enter a number")


def predict_match():
    print()
    print("─" * 55)
    print("  MATCH PREDICTOR — Enter Team Statistics")
    print("─" * 55)

    home = input("  Home team name: ").strip() or "Home Team"
    away = input("  Away team name: ").strip() or "Away Team"

    print(f"\n  --- {home} (HOME) ---")
    hf  = ask_float("  Form points last 5 matches", 0, 15)
    hgs = ask_float("  Average goals scored per game", 0, 5)
    hgc = ask_float("  Average goals conceded per game", 0, 5)
    hst = ask_float("  Average shots on target per game", 0, 15)
    hp  = ask_float("  Average possession %", 25, 75)
    hlp = ask_int("  Current league position", 1, 20)
    hi  = ask_int("  Number of injured key players", 0, 10)

    print(f"\n  --- {away} (AWAY) ---")
    af  = ask_float("  Form points last 5 matches", 0, 15)
    ags = ask_float("  Average goals scored per game", 0, 5)
    agc = ask_float("  Average goals conceded per game", 0, 5)
    ast = ask_float("  Average shots on target per game", 0, 15)
    alp = ask_int("  Current league position", 1, 20)
    ai  = ask_int("  Number of injured key players", 0, 10)

    h2h = ask_int("  Head-to-head: home wins in last 5 meetings", 0, 5)

    match_data = {
        "home_form": hf, "away_form": af,
        "home_goals_scored": hgs, "away_goals_scored": ags,
        "home_goals_conceded": hgc, "away_goals_conceded": agc,
        "home_shots_on_target": hst, "away_shots_on_target": ast,
        "home_possession": hp,
        "h2h_home_wins": h2h,
        "home_league_pos": hlp, "away_league_pos": alp,
        "home_injuries": hi, "away_injuries": ai,
    }

    input_df = pd.DataFrame([match_data])
    input_imputed = pd.DataFrame(imputer.transform(input_df), columns=input_df.columns)
    probabilities = model.predict_proba(input_imputed)[0]
    classes = le.classes_

    print()
    print("─" * 55)
    print(f"  PREDICTION: {home} vs {away}")
    print("─" * 55)

    for cls, prob in sorted(zip(classes, probabilities), key=lambda x: -x[1]):
        bar = "█" * int(prob * 40)
        label = cls.replace("Home Win", f"{home} Win").replace("Away Win", f"{away} Win")
        print(f"  {label:<20} {bar} {prob*100:.1f}%")

    best = classes[np.argmax(probabilities)]
    best_label = best.replace("Home Win", f"{home} Win").replace("Away Win", f"{away} Win")
    print()
    print(f"  🏆 Most likely outcome: {best_label}")
    print("─" * 55)
    print("  ⚠️  For entertainment purposes only.")


print()
print("=" * 55)
print("  Football Match Outcome Predictor")
print("=" * 55)

while True:
    predict_match()
    again = input("\n  Predict another match? (yes/no): ").strip().lower()
    if again not in ["yes", "y"]:
        print("\n  Session ended. Enjoy the game!\n")
        break
