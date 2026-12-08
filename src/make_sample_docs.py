import os

os.makedirs("data/docs", exist_ok=True)

DOCS = {
"sample_angina.txt": """Angina is chest discomfort caused by reduced blood flow to the heart muscle, usually from narrowed coronary arteries. Typical angina is a pressure or tightness in the chest that appears with physical effort or stress and eases with rest. Atypical angina has some but not all of these features. Chest pain that does not look like angina can have other causes, such as muscles, the stomach, or the lungs. Some people with coronary artery disease have no chest pain at all, which is called silent ischemia, and it is more common in people with diabetes and in older adults.""",

"sample_exercise_test.txt": """An exercise stress test records the heart rhythm and blood pressure while a person walks on a treadmill or rides a bike. Doctors look for chest pain during exercise, a low maximum heart rate, and changes on the electrocardiogram. ST segment depression during exercise suggests that part of the heart muscle is not getting enough blood. A larger ST depression and a downward sloping ST segment are more concerning than a small change. A thallium or nuclear stress test adds images that show blood flow to the heart muscle and can reveal areas with reduced flow.""",

"sample_cholesterol_bp.txt": """High blood cholesterol, especially high LDL cholesterol, raises the risk of fatty deposits in the arteries. High blood pressure makes the heart work harder and damages artery walls over time. Blood pressure of 140 over 90 or higher is generally considered high. A total cholesterol level of 240 mg/dL or higher is considered high. Lifestyle changes such as healthy eating, regular activity, not smoking, and keeping a healthy weight lower the risk, and doctors may also prescribe medicines.""",

"sample_diabetes_risk.txt": """Diabetes and high fasting blood sugar increase the risk of coronary heart disease. A fasting blood sugar above 126 mg/dL on repeated tests suggests diabetes, and a level above 100 mg/dL may show prediabetes. High blood sugar damages blood vessels and nerves over time. People with diabetes may feel less chest pain during a heart problem, so regular check-ups and risk factor control are important.""",

"sample_risk_factors.txt": """Risk factors for coronary heart disease include older age, male sex, high blood pressure, high cholesterol, diabetes, smoking, being overweight, low physical activity, and a family history of early heart disease. The more risk factors a person has, the higher the chance of heart disease. Many risk factors can be changed. A prediction from a computer model is not a diagnosis, and anyone with chest pain, shortness of breath, or fainting should seek medical care.""",

"sample_ecg.txt": """A resting electrocardiogram, or ECG, records the electrical activity of the heart. It can show an abnormal rhythm, signs of a past heart attack, thickening of the heart muscle, or ST and T wave changes. A normal resting ECG does not rule out coronary artery disease, because problems may only appear during exercise. Doctors use the ECG together with symptoms, risk factors, and other tests.""",
}

for name, text in DOCS.items():
    with open(f"data/docs/{name}", "w", encoding="utf-8") as f:
        f.write(text)
print("Wrote", len(DOCS), "files to data/docs")