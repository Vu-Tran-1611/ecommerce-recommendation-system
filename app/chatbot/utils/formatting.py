from datetime import date


# Format a price as text like "$1,199" or "$36.50", so the model copies it instead of formatting it
def money(value: float) -> str:
    return f"${value:,.0f}" if float(value).is_integer() else f"${value:,.2f}"


# Format an ISO date like "2027-01-20" as "January 20, 2027"
def long_date(value: str) -> str:
    day = date.fromisoformat(value)
    return f"{day:%B} {day.day}, {day.year}"
