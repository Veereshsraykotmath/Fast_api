from fastapi import FastAPI 
from pydantic import BaseModel
import joblib

app=FastAPI()
model=joblib.load("Loan_model.joblib")

class LoanRequest(BaseModel):
    Age:int
    Salary:float

#Home endpoint
@app.get("/")
def home():
    return{
        "message":"Loan prediction API is running"
    }
#Prediction endpoint 
@app.post("/predict")
def predict(data:LoanRequest):
    input_data=[[data.Age,data.Salary]]
    prediction=model.predict(input_data)
    if prediction[0]==1:
        result="Loan approved"
    else:
        result="Loan rejected"
    return{
        "prediction":result
    }
    

#