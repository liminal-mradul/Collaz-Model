import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.model_selection import train_test_split

# --- STEP 1: LOAD AND TRAIN YOUR MODEL (Same code as before) ---
# This part is just to demonstrate where the saving step fits in
df = pd.read_csv('collatz_dataset.csv')
features = ['peak_value', 'even_count', 'odd_count', 'log_start_number', 'log_peak_value']
target = 'sequence_length'
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the LightGBM model
lgb_regressor = lgb.LGBMRegressor(
    objective='regression',
    metric='mse',
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=63,
    random_state=42
)
lgb_regressor.fit(X_train, y_train)

# --- STEP 2: SAVE THE TRAINED MODEL ---
# The model object is `lgb_regressor`
# It will be saved as a file named 'collatz_model.pkl'
joblib.dump(lgb_regressor, 'collatz_model.pkl')
print("Model saved successfully as 'collatz_model.pkl'")

# --- STEP 3: DEMONSTRATE LOADING THE MODEL ---
# To use the model later, you just need to load it back from the file
print("\nLoading the saved model...")
loaded_model = joblib.load('collatz_model.pkl')
print("Model loaded successfully!")
