import pickle
import os
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np

# Dummy dataset (replace with real one if you have)
data = pd.DataFrame({
    'age': np.random.randint(20, 70, 100),
    'bp': np.random.randint(80, 160, 100),
    'glucose': np.random.randint(70, 200, 100),
    'bmi': np.random.uniform(18, 35, 100),
    'heart_rate': np.random.randint(60, 110, 100),
    'risk': np.random.choice(['Low', 'Medium', 'High'], 100)
})

# Convert risk to numbers
data['risk_encoded'] = data['risk'].map({'Low': 0, 'Medium': 1, 'High': 2})

X = data[['age', 'bp', 'glucose', 'bmi', 'heart_rate']]
y = data['risk_encoded']

scaler= StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestClassifier()
model.fit(X_scaled, y)

# Save in the same folder as this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
pickle.dump(model, open(os.path.join(BASE_DIR, 'model.pkl'), 'wb'))
pickle.dump(scaler, open(os.path.join(BASE_DIR, 'scaler.pkl'), 'wb'))

print(f"✅ Model and scaler saved in: {BASE_DIR}")