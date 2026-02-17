import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

# 1. Load the dataset
df = pd.read_csv('rainfall in india 1901-2015.csv')

# 2. Data Pre-processing: Fill missing values with the mean
df = df.fillna(df.mean(numeric_only=True))

# 3. Encoding: Convert Subdivision names to numbers
le = LabelEncoder()
df['SUBDIVISION_ENC'] = le.fit_transform(df['SUBDIVISION'])

# 4. Feature Selection: Match the order your app.py expects
X = df[['SUBDIVISION_ENC', 'YEAR', 'JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']]

# 5. Target (y): High rainfall logic (Annual > 2000mm)
y = (df['ANNUAL'] > 2000).astype(int)

# 6. Scaling: Normalize the data ranges
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 7. Model Building
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)

# 8. EXPORT THE GOD-LEVEL FILES
pickle.dump(model, open('Rainfall.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))
pickle.dump(le, open('encoder.pkl', 'wb'))

print("✅ All brain files (Rainfall.pkl, scaler.pkl, encoder.pkl) generated successfully!")