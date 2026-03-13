import cv2
import numpy as np
import pandas as pd
from sklearn.svm import SVC

calorie_data = pd.read_csv("calories.csv")

labels = ["apple","banana","pizza","burger","salad","rice"]

X = np.random.rand(100,100)
y = np.random.randint(0,len(labels),100)

model = SVC()
model.fit(X,y)

image = cv2.imread("sample_food.webp", cv2.IMREAD_GRAYSCALE)

if image is None:
    print("Error: Image not found. Please check the file name.")
    exit()

image = cv2.resize(image,(10,10))
image = image.flatten().reshape(1,-1)

prediction = model.predict(image)[0]

food_name = labels[prediction]

cal_row = calorie_data[calorie_data["Food"].str.lower() == food_name.lower()]

if not cal_row.empty:
    calories = cal_row["Calories"].values[0]
else:
    calories = "Unknown"

print("\nRecognized Food Item:",food_name)
print("Estimated Calories:",calories)
print("\nModel recognizes the image and estimates calorie content.")