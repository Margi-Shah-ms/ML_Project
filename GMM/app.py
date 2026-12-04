from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

try:
    sheet_name = int(sheet_input) if sheet_input.strip().isdigit() else sheet_input.strip()
    default_xlsx = BASE_DIR / "GMM.xlsx"
    if not default_xlsx.exists():
        fallback_xlsx = BASE_DIR / "GMM-Based (Responses).xlsx"
        if fallback_xlsx.exists():
            default_xlsx = fallback_xlsx
        else:
            xlsx_files = sorted(BASE_DIR.glob("*.xlsx"))
            if xlsx_files:
                default_xlsx = xlsx_files[0]

    data_source = uploaded_file if uploaded_file is not None else default_xlsx
    raw_df, df_model, x_scaled = load_and_preprocess(data_source, sheet_name=sheet_name)
except FileNotFoundError:
    st.error(
        f"Could not find 'GMM.xlsx' in '{BASE_DIR}'. Please upload an '.xlsx' file from the sidebar or place 'GMM.xlsx' in the same folder as app.py."
    )
    st.stop()
except Exception as e:
    st.error(f"Error loading or preprocessing the Excel file: {e}")
    st.stop()
