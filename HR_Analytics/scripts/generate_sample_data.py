"""One-off generator for the bundled synthetic HR dataset (data/sample_hr_data.csv).

Not part of the application runtime - run manually if the sample dataset needs regenerating:
    python scripts/generate_sample_data.py
"""
import random
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_hr_data.csv"

random.seed(42)

DEPARTMENTS = ["Sales", "Research & Development", "Human Resources"]
JOB_ROLES = {
    "Sales": ["Sales Executive", "Sales Representative", "Sales Manager"],
    "Research & Development": ["Research Scientist", "Laboratory Technician", "Manufacturing Director"],
    "Human Resources": ["HR Specialist", "HR Manager"],
}
EDUCATION_FIELDS = ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"]
GENDERS = ["Male", "Female"]
MARITAL = ["Single", "Married", "Divorced"]
TRAVEL = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]

N = 500
rows = []
for i in range(1, N + 1):
    dept = random.choice(DEPARTMENTS)
    role = random.choice(JOB_ROLES[dept])
    age = random.randint(21, 60)
    tenure = min(random.randint(0, 25), max(age - 21, 0))
    overtime = random.choices(["Yes", "No"], weights=[0.3, 0.7])[0]
    satisfaction = random.randint(1, 4)
    work_life_balance = random.randint(1, 4)
    distance = random.randint(1, 30)
    monthly_income = random.randint(2500, 20000)

    # Attrition probability driven by a few realistic factors (grounds the "patterns" the app finds).
    risk = 0.06
    if overtime == "Yes":
        risk += 0.18
    if satisfaction <= 2:
        risk += 0.15
    if tenure <= 1:
        risk += 0.12
    if distance > 20:
        risk += 0.08
    if monthly_income < 4000:
        risk += 0.10
    attrition = "Yes" if random.random() < min(risk, 0.85) else "No"

    rows.append(
        {
            "EmployeeID": i,
            "Age": age,
            "Gender": random.choice(GENDERS),
            "MaritalStatus": random.choice(MARITAL),
            "Department": dept,
            "JobRole": role,
            "EducationField": random.choice(EDUCATION_FIELDS),
            "BusinessTravel": random.choice(TRAVEL),
            "DistanceFromHome": distance,
            "YearsAtCompany": tenure,
            "MonthlyIncome": monthly_income,
            "OverTime": overtime,
            "JobSatisfaction": satisfaction,
            "WorkLifeBalance": work_life_balance,
            "PerformanceRating": random.randint(1, 4),
            "Attrition": attrition,
        }
    )

import csv

with OUT_PATH.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} rows to {OUT_PATH}")
