from __future__ import annotations

import re
from collections.abc import Iterable

# Deliberately conservative names for common direct identifiers. This is a
# guardrail, not a guarantee that a dataset is anonymous or legally de-identified.
_DIRECT_IDENTIFIER_NAMES = {
    "name", "fullname", "firstname", "middlename", "lastname", "surname",
    "email", "emailaddress", "phone", "phonenumber", "mobile", "telephone",
    "address", "street", "streetaddress", "postaladdress", "postcode", "zipcode",
    "dateofbirth", "birthdate", "dob", "patientid", "patientidentifier",
    "medicalrecordnumber", "mrn", "healthrecordnumber", "nationalid",
    "nationalidentificationnumber", "socialsecuritynumber", "ssn", "passportnumber",
    "insuranceid", "policyholdername", "contactperson",
}


def _normalise_column(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def direct_identifier_columns(columns: Iterable[object]) -> list[str]:
    flagged: list[str] = []
    for column in columns:
        normalized = _normalise_column(column)
        looks_like_identifier = (
            normalized in _DIRECT_IDENTIFIER_NAMES
            or bool(re.search(r"(?:patient|medicalrecord|healthrecord|national|socialsecurity).*(?:id|number|identifier)", normalized))
            or bool(re.search(r"(?:first|middle|last|full)name", normalized))
        )
        if looks_like_identifier:
            flagged.append(str(column)[:100])
    return flagged


def assert_no_direct_identifier_columns(columns: Iterable[object]) -> None:
    flagged = direct_identifier_columns(columns)
    if flagged:
        # Only column labels are returned; never include cell values in errors/logs.
        raise ValueError(
            "Dataset contains columns that appear to hold direct identifiers: "
            + ", ".join(flagged)
            + ". Remove or properly de-identify these fields before uploading."
        )
