#!/usr/bin/env python
# coding: utf-8

# In[2]:


# Basic libraries
import numpy as np
import pandas as pd

# Visualization (for later steps)
import matplotlib.pyplot as plt
import seaborn as sns

# Settings
pd.set_option("display.max_columns", None)


# In[4]:


# Expected dataset columns
expected_columns = [
    "pickup_datetime",
    "pickup_latitude",
    "pickup_longitude",
    "dropoff_latitude",
    "dropoff_longitude",
    "passenger_count",
    "fare_amount"
]

expected_columns


# In[6]:


# Input features
input_features = [
    "pickup_latitude",
    "pickup_longitude",
    "dropoff_latitude",
    "dropoff_longitude",
    "pickup_datetime",
    "passenger_count"
]

# Target variable
target = "fare_amount"

input_features, target


# In[8]:


print("Problem Type : Regression")
print("Goal         : Predict taxi fare amount")
print("Inputs       :", input_features)
print("Target       :", target)


# In[18]:


# Load the dataset
df = pd.read_csv("C:/Users/HP/Downloads/taxi_fare dataset.csv")

# Display first 5 rows
df.head()


# In[20]:


df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])


# In[22]:


import numpy as np

def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

df["distance_km"] = haversine(
    df["pickup_latitude"],
    df["pickup_longitude"],
    df["dropoff_latitude"],
    df["dropoff_longitude"]
)

df[["distance_km"]].head()


# In[24]:


df["hour"] = df["pickup_datetime"].dt.hour
df["weekday"] = df["pickup_datetime"].dt.weekday


# In[26]:


df = df[(df["distance_km"] > 0) & (df["distance_km"] < 200)]
df.shape


# In[28]:


features = ["distance_km", "passenger_count", "hour", "weekday"]
target = "fare_amount"

df[features + [target]].head()


# In[30]:


import matplotlib.pyplot as plt

plt.scatter(df["distance_km"], df["fare_amount"], alpha=0.3)
plt.xlabel("Distance (km)")
plt.ylabel("Fare Amount")
plt.title("Distance vs Fare")
plt.show()


# In[32]:


X = df[["distance_km", "passenger_count", "hour", "weekday"]]
y = df["fare_amount"]


# In[34]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train.shape, X_test.shape


# In[36]:


from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor


# In[38]:


model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ))
])


# In[40]:


model.fit(X_train, y_train)


# In[42]:


train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print("Training R² Score:", train_score)
print("Testing R² Score :", test_score)


# In[44]:


y_pred = model.predict(X_test)

y_pred[:5]


# In[46]:


from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("MAE :", mae)
print("RMSE:", rmse)


# In[48]:


import joblib

joblib.dump(model, "taxi_fare_model.pkl")


# In[50]:


import joblib

model = joblib.load("taxi_fare_model.pkl")


# In[52]:


import pandas as pd

sample_trip = pd.DataFrame({
    "distance_km": [5.2],
    "passenger_count": [2],
    "hour": [14],
    "weekday": [3]
})

sample_trip


# In[54]:


predicted_fare = model.predict(sample_trip)
predicted_fare


# In[56]:


print(f"Predicted Taxi Fare: {predicted_fare[0]:.2f}")


# In[58]:


get_ipython().system('pip install streamlit requests')


# In[60]:


get_ipython().run_cell_magic('writefile', 'streamlit_app.py', 'import streamlit as st\nimport requests\n\nst.set_page_config(page_title="Taxi Fare Prediction", layout="centered")\n\nst.title("🚕 Taxi Fare Prediction")\nst.write("Enter trip details to predict the taxi fare")\n\n# User inputs\ndistance = st.number_input("Trip Distance (km)", min_value=0.1, value=5.0)\npassengers = st.slider("Passenger Count", 1, 8, 1)\nhour = st.slider("Hour of Day", 0, 23, 12)\nweekday = st.slider("Day of Week (0 = Monday, 6 = Sunday)", 0, 6, 3)\n\n# Predict button\nif st.button("Predict Fare"):\n    payload = {\n        "distance_km": distance,\n        "passenger_count": passengers,\n')


# In[66]:


get_ipython().system('pip install uvicorn fastapi')


# In[68]:


get_ipython().system('uvicorn --version')


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




