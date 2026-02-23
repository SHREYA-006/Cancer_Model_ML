import joblib as jb
import pandas as pd


model=jb.load('cancer.pkl')
sampleData=pd.DataFrame({'id':[938476], 'radius_mean':[11.42], 'texture_mean':[10.38], 'perimeter_mean':[133.9],
       'area_mean':[1006], 'smoothness_mean':[0.09387], 'compactness_mean':[0.2458], 'concavity_mean':[0.1859],
       'concave points_mean':[0.1279], 'symmetry_mean':[0.2419], 'fractal_dimension_mean':[0.05697],
       'radius_se':[0.5435], 'texture_se':[0.9053], 'perimeter_se':[8.589], 'area_se':[94.03], 'smoothness_se':[0.00615],
       'compactness_se':[0.03502], 'concavity_se':[0.05688], 'concave points_se':[0.01587], 'symmetry_se':[0.03003],
       'fractal_dimension_se':[0.009208], 'radius_worst':[22.88], 'texture_worst':[17.33],
       'perimeter_worst':[152.5], 'area_worst':[2019], 'smoothness_worst':[0.1444],
       'compactness_worst':[0.205], 'concavity_worst':[0.4504], 'concave points_worst':[0.2654],
       'symmetry_worst':[0.275], 'fractal_dimension_worst':[0.1189] })
predicted_output=model.predict(sampleData)
print(predicted_output)
# if predicted_output=='M':
#     print("person is cancerous")
# else:
#     print("person is not cancerous")
        