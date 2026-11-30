from django.shortcuts import render

# Create your views here.
import os
import joblib
from django.shortcuts import render

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = joblib.load(os.path.join(BASE, "..", "electricity_model.pkl"))

def home(request):
    result = None
    if request.method == "POST":
        try:
            units = float(request.POST["units_consumed"])
            hours = float(request.POST["hours_used"])
            family = float(request.POST["family_size"])

            pred = MODEL.predict([[units, hours, family]])[0]
            result = f"Estimated Bill: ₹{pred:,.2f}"
        except Exception as e:
            result = f"Error: {e}"
    return render(request, "home.html", {"result": result})