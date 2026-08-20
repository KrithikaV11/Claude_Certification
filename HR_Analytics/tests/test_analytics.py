import pandas as pd
import pytest

from src.analytics import attrition_by_dimension, compute_kpis, find_attrition_column, identify_attrition_drivers

DF = pd.DataFrame(
    {
        "Department": ["Sales", "Sales", "R&D", "R&D", "R&D"],
        "OverTime": ["Yes", "No", "Yes", "No", "No"],
        "YearsAtCompany": [1, 10, 2, 8, 9],
        "MonthlyIncome": [3000, 9000, 3200, 8800, 9500],
        "JobSatisfaction": [1, 4, 2, 4, 3],
        "Attrition": ["Yes", "No", "Yes", "No", "No"],
    }
)


def test_find_attrition_column():
    assert find_attrition_column(DF) == "Attrition"
    assert find_attrition_column(DF.drop(columns=["Attrition"])) is None


def test_compute_kpis():
    kpis = compute_kpis(DF)
    assert kpis["headcount"] == 5
    assert kpis["attrition_count"] == 2
    assert kpis["attrition_rate"] == 40.0
    assert kpis["avg_tenure_years"] == round(DF["YearsAtCompany"].mean(), 1)


def test_compute_kpis_without_attrition_column():
    kpis = compute_kpis(DF.drop(columns=["Attrition"]))
    assert kpis["attrition_rate"] is None
    assert kpis["attrition_count"] is None


def test_attrition_by_dimension():
    result = attrition_by_dimension(DF, "Department")
    sales_row = result[result["Department"] == "Sales"].iloc[0]
    rd_row = result[result["Department"] == "R&D"].iloc[0]
    assert sales_row["attrition_rate"] == 50.0
    assert rd_row["attrition_rate"] == pytest.approx(33.3, abs=0.1)


def test_identify_attrition_drivers_returns_ranked_factors():
    drivers = identify_attrition_drivers(DF)
    assert len(drivers) > 0
    factor_names = {d["factor"] for d in drivers}
    assert "YearsAtCompany" in factor_names or "MonthlyIncome" in factor_names or "OverTime" in factor_names


def test_identify_attrition_drivers_empty_without_attrition_column():
    assert identify_attrition_drivers(DF.drop(columns=["Attrition"])) == []
