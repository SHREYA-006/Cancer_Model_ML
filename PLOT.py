import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression,Lasso,Ridge
from sklearn.neighbors import KNeighborsRegressor

x=np.arange(0,10,0.1)#1D
y=(2*x)+(x**2)#1D
x=x.reshape(-1,1)#2D


model=KNeighborsRegressor(n_neighbors=1)
model.fit(x,y)
print("Model trained successfully")
y_predicted=model.predict(x)
# y_predicted=y_predicted.reshape(-1,1)


plt.plot(x,y,label='original Y')
plt.plot(x,y_predicted,label='predicted y')
accuracy=r2_score(y,y_predicted)
print(accuracy)
# To find Error

error=y-y_predicted
plt.plot(x,error,label='Error')


plt.xlabel('sample')
plt.ylabel('outcome')
plt.legend()
plt.show()

#if KNN is failed then we will shift to other models
#1 kernel regression
#2 logistic regression
#3 SVM
#4 Decision Tree
#5 Random Forest
