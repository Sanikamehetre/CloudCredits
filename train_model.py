import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle

# Step 1: Load your dataset
data = pd.read_csv('final_dataset.csv')

# Step 2: Define features and target (change as per your CSV)
X = data.drop('price', axis=1)  # 'price' is your target column
y = data['price']

# Step 3: Specify numerical and categorical features
numerical = ['beds', 'baths', 'size']       # replace with your numeric columns
categorical = ['zip_code']                  # replace with your categorical column(s)

# Step 4: Create preprocessing pipeline
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numerical),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical)
])

# Step 5: Full pipeline = preprocessing + model
pipe = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', Ridge())
])

# Step 6: Train the model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe.fit(X_train, y_train)

# Step 7: Save the trained pipeline to .pkl file
with open('RidgeModel.pkl', 'wb') as f:
    pickle.dump(pipe, f)

print("✅ RidgeModel.pkl created successfully!")
