import pandas as pd
import numpy as np
import random

# Set size of the dataset
num_rows = 10000

data = []
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
sectors = ['Household', 'Farmer', 'Institution']

for i in range(num_rows):
    sector = random.choice(sectors)
    month = random.choice(months)
    weather = random.choice(['Sunny', 'Rainy', 'Cloudy'])
    day_type = random.choice(['Weekday', 'Weekend'])
    
    # Weather-dependent features
    temp = round(random.uniform(15, 45), 1) if weather == 'Sunny' else round(random.uniform(10, 25), 1)
    humidity = round(random.uniform(30, 60), 1) if weather == 'Sunny' else round(random.uniform(70, 95), 1)
    
    if sector == 'Household':
        sub_cat = random.choice(['Apartment', 'Villa'])
        scale = random.randint(1, 8) # Number of residents
        soil_moist = round(random.uniform(20, 60), 1)
        base_usage = scale * 150 # 150L per person
    elif sector == 'Farmer':
        sub_cat = random.choice(['Rice', 'Wheat', 'Tomato', 'Corn'])
        scale = round(random.uniform(1.0, 10.0), 1) # Acres
        soil_moist = round(random.uniform(10, 40), 1)
        base_usage = scale * 2000 # High agricultural base
    else: # Institution
        sub_cat = random.choice(['Hostel', 'College', 'Hospital'])
        scale = random.randint(50, 500) # Capacity
        soil_moist = 0 # Not applicable
        base_usage = scale * 100

    # Logic-based usage calculation
    weather_factor = 1.2 if temp > 30 else 0.8
    usage = base_usage * weather_factor * random.uniform(0.9, 1.1)
    prev_usage = usage * random.uniform(0.8, 1.2)
    
    # Anomaly Logic (5% chance of leak/theft)
    anomaly = 0
    if random.random() < 0.05:
        usage *= random.uniform(2.5, 5.0) # Massive spike
        anomaly = 1

    data.append([sector, sub_cat, scale, weather, temp, humidity, soil_moist, day_type, month, round(prev_usage, 2), round(usage, 2), anomaly])

# Create and save CSV
cols = ['Sector', 'Sub_Category', 'Size/Scale', 'Weather', 'Temp', 'Humidity', 'Soil_Moisture', 'Day_Type', 'Month', 'Previous_Usage', 'Water_Usage', 'Anomaly']
df = pd.DataFrame(data, columns=cols)
df.to_csv('large_water_conservation_data.csv', index=False)
print("Generated large dataset with 10,000 rows!")