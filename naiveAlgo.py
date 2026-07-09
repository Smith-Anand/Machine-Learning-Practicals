import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

import matplotlib.pyplot as plt

df=pd.read_excel(r"C:/Users/student/Desktop/ML_Tasks/2_07_26/Practical.xlsx")
le= LabelEncoder()
df_encoded= df.apply(le.fit_transform)
x= df_encoded.drop('BuysComputer',axis=1)
y=df_encoded['BuysComputer']

model = GaussianNB()
model.fit(x,y)
predict = model.predict([[0,2,1,1]])
result = "Yes"  if predict[0]==1 else "No"
print(f"Prediction for ...:{result}")
accuracy= accuracy_score(y,predict)
print(accuracy)



