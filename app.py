from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
import pandas as pd
import pickle

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# ✅ LOAD SAVED FILES
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))



@app.get("/")
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
def predict(
    request: Request,
    annual_income: float = Form(...),
    loan_amount: float = Form(...),
    credit_score: float = Form(...)
):

    input_data = pd.DataFrame([{
        "annual_income": annual_income,
        "loan_amount": loan_amount,
        "credit_score": credit_score
    }])

    input_data = pd.get_dummies(input_data)
    input_data = input_data.reindex(columns=columns, fill_value=0)

    prediction = model.predict(input_data)[0]

    return templates.TemplateResponse(
        "index.html",
        {"request": request, "result": prediction}
    )