from django.shortcuts import render, redirect
from .models import user_data
import requests
import os
import joblib
import pandas as pd
from django.db.models import Q
import numpy as np
from django.contrib import messages
import shap
# def home(request):
#     if request.method == "POST":
#         recaptcha_response = request.POST.get('g-recaptcha-response')
#         data = {
#             'secret': '6LfZZY8rAAAAAA_ZiHRGsQNgIWU_OJFXaYq-3019',  # You can also use settings.RECAPTCHA_SECRET_KEY
#             'response': recaptcha_response
#         }
#         r = requests.post('https://www.google.com/recaptcha/api/siteverify', data=data)
#         result = r.json()
#
#         if result.get('success'):
#             # reCAPTCHA passed
#             # return render(request, 'dashboard.html')
#             return redirect('model/')
#
#         else:
#             # reCAPTCHA failed
#             return render(request, 'index.html', {'error': 'Invalid reCAPTCHA. Please try again.'})
#
#     return render(request, 'index.html')

def home(request):
    if request.method == "POST":
        username = request.POST.get('username')
        password = request.POST.get('password')

        user = user_data.objects.filter(
            Q(email=username) | Q(name=username)
        ).first()

        if user is None or user.password != password:
            messages.error(request, "Invalid email or password")
            return redirect('index')  # Redirect instead of render

        # ReCAPTCHA validation
        # recaptcha_response = request.POST.get('g-recaptcha-response')
        # data = {
        #     'secret': '6LfZZY8rAAAAAA_ZiHRGsQNgIWU_OJFXaYq-3019',
        #     'response': recaptcha_response
        # }
        # r = requests.post('https://www.google.com/recaptcha/api/siteverify', data=data)
        # result = r.json()
        #
        # if not result.get('success'):
        #     messages.error(request, "Invalid reCAPTCHA")
        #     return redirect('index')

        # LOGIN SUCCESS
        return redirect('/model/')

    return render(request, 'index.html')


# Create your views here.

# def register(request):
#     if request.method == 'POST':
#         NAME = request.POST['NAME']
#         EMAIL = request.POST['EMAIL']
#         PASSWORD = request.POST['PASSWORD']
#
#         s = user_data(name=NAME, email=EMAIL, password=PASSWORD)
#         s.save()
#
#         return redirect(home)
#     return render(request, 'register.html')
def register(request):
    if request.method == 'POST':
        NAME = request.POST.get('NAME')
        EMAIL = request.POST.get('EMAIL')
        PASSWORD = request.POST.get('PASSWORD')

        # Check duplicate username or email
        if user_data.objects.filter(Q(name=NAME) | Q(email=EMAIL)).exists():
            messages.error(request, "User already exists!")
            return redirect('register')  # <-- Redirect to clear POST

        # Create new user
        user_data.objects.create(name=NAME, email=EMAIL, password=PASSWORD)
        messages.success(request, "Registration successful! Please login.")
        return redirect('index')  # redirect to login

    return render(request, 'register.html')

def dashboard(request):
    user = user_data.objects.all()
    return render(request, "dashboard.html", {'users': user})




# def login(req):
#     if req.method == 'POST':
#         email = req.POST.get('username')
#         password = req.POST.get('password')
#         try:
#             user = user_data.objects.get(email=email, password=password)
#             return redirect('dashboard')  # Use name if you have it in urls.py
#         except user_data.DoesNotExist:
#             return render(req, 'index.html', {'error': 'Invalid email or password'})
#
#     return render(req, 'index.html')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "ml/xgb_model.pkl"))
encoders = joblib.load(os.path.join(BASE_DIR, "ml/feature_encoders.pkl"))
target_encoder = joblib.load(os.path.join(BASE_DIR, "ml/target_encoder.pkl"))
explainer = joblib.load(os.path.join(BASE_DIR, "ml/shap_explainer.pkl"))


# =========================
# Utility
# =========================
def safe_value(value, encoder):
    if value is None or value == "" or value not in encoder.classes_:
        return encoder.classes_[0]
    return value


# =========================
# Main View
# =========================
def recommend_view(request):
    if request.method == "POST":

        # 1️⃣ Collect user input
        user_input = {
            "education_level": request.POST.get("education_level"),
            "stream": request.POST.get("stream"),
            "tech_comfort": request.POST.get("tech_comfort"),
            "interest_domain": request.POST.get("interest_domain"),
            "programming_level": request.POST.get("programming_level"),
            "career_goal": request.POST.get("career_goal"),
            "preferred_duration": request.POST.get("preferred_duration"),
            "budget_range": request.POST.get("budget_range"),
        }

        # 2️⃣ Convert to DataFrame
        df = pd.DataFrame([user_input])

        # 3️⃣ Encode safely
        for col in df.columns:
            df[col] = encoders[col].transform(
                [safe_value(df[col].iloc[0], encoders[col])]
            )

        # 4️⃣ Predict probabilities
        probs = model.predict_proba(df)[0]

        # 5️⃣ Top-3 course recommendations
        top3_idx = np.argsort(probs)[-3:][::-1]
        courses = target_encoder.inverse_transform(top3_idx)
        scores = probs[top3_idx]

        results = []
        for course, score in zip(courses, scores):
            percent = round(score * 100, 1)

            if percent >= 60:
                level = "Strong Match"
            elif percent >= 35:
                level = "Good Match"
            else:
                level = "Low Match"

            results.append({
                "course": course,
                "percent": percent,
                "level": level
            })

        # =========================
        # 6️⃣ SHAP (NORMALIZED + TOP-3)
        # =========================
        shap_values = explainer.shap_values(df)

        # Handle all SHAP output formats
        if isinstance(shap_values, list):
            shap_row = shap_values[top3_idx[0]][0]
        else:
            shap_row = shap_values[0]

        FEATURE_MAP = {
            "interest_domain": "Interest match",
            "programming_level": "Programming readiness",
            "education_level": "Education suitability",
            "career_goal": "Career alignment",
            "budget_range": "Budget compatibility",
            "preferred_duration": "Duration preference",
            "tech_comfort": "Technical comfort"
        }

        # Collect raw SHAP impacts
        raw_impacts = []
        for i, col in enumerate(df.columns):
            shap_val = shap_row[i]
            impact = float(np.mean(np.abs(shap_val)))
            raw_impacts.append((col, impact))

        # Normalize impacts so total = 100%
        total_impact = sum(val for _, val in raw_impacts) or 1

        strong_reasons = []

        for col, impact in raw_impacts:
            percent = round((impact / total_impact) * 100, 1)

            if percent >= 40:
                strength = "Very High"
            elif percent >= 25:
                strength = "Good"
            elif percent >= 10:
                strength = "Moderate"
            else:
                strength = "Low"

            if col in FEATURE_MAP:
                strong_reasons.append({
                    "feature": FEATURE_MAP[col],
                    "percent": percent,
                    "strength": strength
                })

        # 🔥 Always show TOP-3 reasons
        strong_reasons = sorted(
            strong_reasons,
            key=lambda x: x["percent"],
            reverse=True
        )[:3]

        return render(request, "result.html", {
            "results": results,
            "strong_reasons": strong_reasons
        })

    return render(request, "form.html")
