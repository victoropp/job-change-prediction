import pandas as pd

from src.preprocessing import preprocess_dataframe


def test_engineer_features_creates_numeric_columns() -> None:
    sample = {
        "enrollee_id": 1,
        "city": "city_1",
        "city_development_index": 0.8,
        "gender": "Male",
        "relevent_experience": "Has relevent experience",
        "enrolled_university": "full_time_course",
        "education_level": "Masters",
        "major_discipline": "STEM",
        "experience": ">20",
        "company_size": "50-99",
        "company_type": "Pvt Ltd",
        "last_new_job": "never",
        "training_hours": 40,
        "target": 1,
    }
    df = preprocess_dataframe(pd.DataFrame([sample]))

    assert {"experience_years", "company_size_bucket", "last_new_job_int"}.issubset(df.columns)
    assert "experience" not in df.columns
    assert "company_size" not in df.columns
    assert "last_new_job" not in df.columns
    assert df.loc[0, "experience_years"] == 21.0
    assert df.loc[0, "company_size_bucket"] == 2.0
    assert df.loc[0, "last_new_job_int"] == 0.0
