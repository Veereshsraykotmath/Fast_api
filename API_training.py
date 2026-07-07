import pandas as pd 
from sklearn.ensemble import RandomForestClassifier
import joblib

#load dataset

df=pd.read_csv("customer.csv")
#Feature
X=df[['Age','Salary']]
#target 
y=df['Approved']

#train model
model=RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(X,y)


#Save model
joblib.dump(model,"Loan_model.joblib")
print("Model saved succesfully !!!")
