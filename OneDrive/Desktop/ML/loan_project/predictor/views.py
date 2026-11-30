from django.shortcuts import render

# Create your views here.
import os
import joblib
from django.shortcuts import render

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = joblib.load(os.path.join(BASE, "..", "loan_model.pkl"))

def home(request):
    result = None
    if request.method == "POST":
        try:
            income = float(request.POST["income"])
            credit = float(request.POST["credit_score"])
            amount = float(request.POST["loan_amount"])
            years  = float(request.POST["years_employed"])

            pred = MODEL.predict([[income, credit, amount, years]])[0]
            result = "✅ LOAN APPROVED" if pred == 1 else "❌ LOAN REJECTED"
        except Exception as e:
            result = f"Error: {e}"
    return render(request, "home.html", {"result": result})