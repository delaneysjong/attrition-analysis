import pandas as pd
import pytest

from metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def sample_df():
    """Six employees. Every expected answer below was worked out by hand.

    id  dept   overtime  satisfaction  income  left
    1   Sales  Yes       1             4000    Yes
    2   Sales  Yes       1             5000    Yes
    3   Sales  Yes       2             6000    No
    4   HR     Yes       2             3000    Yes
    5   HR     No        3             7000    No
    6   HR     No        3             8000    No
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "HR"],
            "overtime": ["Yes", "Yes", "Yes", "Yes", "No", "No"],
            "job_satisfaction": [1, 1, 2, 2, 3, 3],
            "monthly_income": [4000, 5000, 6000, 3000, 7000, 8000],
            "attrition": ["Yes", "Yes", "No", "Yes", "No", "No"],
        }
    )


# ---------- attrition_rate ----------

def test_attrition_rate_is_leavers_divided_by_all_employees(sample_df):
    # 3 leavers out of 6 employees
    assert attrition_rate(sample_df) == 50.0


def test_attrition_rate_rounds_to_two_decimals():
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_is_zero_when_nobody_left():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_is_100_when_everybody_left():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


# ---------- attrition_by_department ----------

def test_attrition_by_department_columns(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_values(sample_df):
    result = attrition_by_department(sample_df).set_index("department")
    assert result.loc["Sales", "employees"] == 3
    assert result.loc["Sales", "leavers"] == 2
    assert result.loc["Sales", "attrition_rate"] == 66.67
    assert result.loc["HR", "employees"] == 3
    assert result.loc["HR", "leavers"] == 1
    assert result.loc["HR", "attrition_rate"] == 33.33


def test_attrition_by_department_sorted_highest_rate_first(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result["department"]) == ["Sales", "HR"]


def test_attrition_by_department_counts_add_up_to_totals(sample_df):
    result = attrition_by_department(sample_df)
    assert result["employees"].sum() == len(sample_df)
    assert result["leavers"].sum() == (sample_df["attrition"] == "Yes").sum()


# ---------- attrition_by_overtime ----------

def test_attrition_by_overtime_values(sample_df):
    result = attrition_by_overtime(sample_df).set_index("overtime")
    # Overtime = Yes: ids 1-4, three of them left
    assert result.loc["Yes", "employees"] == 4
    assert result.loc["Yes", "leavers"] == 3
    assert result.loc["Yes", "attrition_rate"] == 75.0
    # Overtime = No: ids 5-6, nobody left
    assert result.loc["No", "employees"] == 2
    assert result.loc["No", "leavers"] == 0
    assert result.loc["No", "attrition_rate"] == 0.0


def test_attrition_by_overtime_counts_add_up_to_totals(sample_df):
    result = attrition_by_overtime(sample_df)
    assert result["employees"].sum() == len(sample_df)
    assert result["leavers"].sum() == 3


# ---------- average_income_by_attrition ----------

def test_average_income_by_attrition_values(sample_df):
    result = average_income_by_attrition(sample_df).set_index("attrition")
    # Leavers: (4000 + 5000 + 3000) / 3 = 4000
    assert result.loc["Yes", "avg_monthly_income"] == 4000.0
    # Stayers: (6000 + 7000 + 8000) / 3 = 7000
    assert result.loc["No", "avg_monthly_income"] == 7000.0


def test_average_income_by_attrition_columns(sample_df):
    result = average_income_by_attrition(sample_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]


# ---------- satisfaction_summary ----------

def test_satisfaction_summary_columns(sample_df):
    result = satisfaction_summary(sample_df)
    assert list(result.columns) == [
        "job_satisfaction",
        "total_employees",
        "leavers",
        "attrition_rate",
    ]


def test_satisfaction_rate_uses_each_levels_own_headcount(sample_df):
    result = satisfaction_summary(sample_df).set_index("job_satisfaction")
    assert result.loc[1, "attrition_rate"] == 100.0  # 2 of 2 left
    assert result.loc[2, "attrition_rate"] == 50.0   # 1 of 2 left
    assert result.loc[3, "attrition_rate"] == 0.0    # 0 of 2 left


def test_satisfaction_rates_are_not_shares_of_all_leavers(sample_df):
    # Guards against the old bug: dividing by total leavers made the rates
    # add up to 100. Real per-level rates here add up to 150.
    result = satisfaction_summary(sample_df)
    assert result["attrition_rate"].sum() == 150.0


def test_satisfaction_summary_sorted_by_level(sample_df):
    result = satisfaction_summary(sample_df)
    assert list(result["job_satisfaction"]) == [1, 2, 3]
