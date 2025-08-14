import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 1. Load training data
df = pd.read_csv('combined_training_data.csv')
features = ['hrv','sleep_hours','avg_heart_rate',
            'training_duration','perceived_soreness',
            'RMSSD','SDNN']

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(
    df[features], df['load_category'], test_size=0.2, random_state=42)

# 3. Train
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
print(f"Test accuracy: {model.score(X_test, y_test):.2%}")

# 4. Save
joblib.dump(model, 'model.joblib')
print("Model saved to model.joblib")
