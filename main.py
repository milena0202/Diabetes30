from fastapi import FastAPI
import uvicorn
import joblib
from pydantic import BaseModel

diabetes_app = FastAPI()

model = joblib.load('model_ (1).pkl')
scaler = joblib.load('scaler (5).pkl')

class DiabetesSchema(BaseModel):
    pregnancies: int
    glucose: float
    blood_pressure: float
    skin_thickness: float
    insulin: float
    bmi: float
    diabetes_pedigree_function: float
    age: int

@diabetes_app.post('/predict/')
async def predict(diabetes:DiabetesSchema):
    diabetes_dict = diabetes.dict()

    features = (
            list(diabetes_dict.values())
    )

    pred = model.predict([features])[0]
    diabet_pred = 'Yes' if pred == 1 else 'No'
    return {"Answer": diabet_pred}

if __name__ == "__main__":
    uvicorn.run(diabetes_app, host="127.0.0.1", port=8003)