import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

data=pd.read_csv(r"C:\Users\Shreya Yadav\python\Cancer project\Cancer.csv")

#print(data.columns)

X=data[['id', 'radius_mean', 'texture_mean', 'perimeter_mean',
       'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean',
       'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
       'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
       'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se',
       'fractal_dimension_se', 'radius_worst', 'texture_worst',
       'perimeter_worst', 'area_worst', 'smoothness_worst',
       'compactness_worst', 'concavity_worst', 'concave points_worst',
       'symmetry_worst', 'fractal_dimension_worst']]
Y=data['diagnosis']

model=KNeighborsClassifier(n_neighbors=1)
model.fit(X,Y)
output=model.predict(X)
accuracy=accuracy_score(Y,output)
print("accuracy=",accuracy)

import joblib as jb
jb.dump(model,"cancer.pkl")
print("Model Saved Successfully")

plt.plot(X,Y)
plt.show()
