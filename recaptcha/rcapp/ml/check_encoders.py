import joblib

encoders = joblib.load("feature_encoders.pkl")

print("🔹 INPUT FEATURES & ALLOWED VALUES\n")

for feature, encoder in encoders.items():
    print(f"Feature: {feature}")
    print(list(encoder.classes_))
    print("-" * 50)
