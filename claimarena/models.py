"""The shapes of the data every agent shares."""
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    # A misspelt or unexpected field should fail loudly, not be ignored.
    model_config = ConfigDict(extra="forbid")


class Patient(Strict):
    name: str
    age: int
    gender: str
    phone: str
    bank_account_ref: str


class Policy(Strict):
    policy_no: str
    insured_name: str
    start_date: date
    end_date: date
    sum_insured: int


class Hospital(Strict):
    name: str
    city: str


class AdmissionForm(Strict):
    patient_name: str
    admitted_on: date
    complaint: str
    note: str


class DischargeSummary(Strict):
    admitted_on: date
    discharged_on: date
    diagnosis: str
    treatment: str
    note: str


class BillItem(Strict):
    item: str
    qty: int
    rate: int
    amount: int


class Bill(Strict):
    bill_no: str
    bill_date: date
    patient_name: str
    days_charged: int
    items: list[BillItem]
    total: int
    note: str


class MedicineEntry(Strict):
    date: date
    given: str


class NursingEntry(Strict):
    date: date
    temperature_f: float
    pulse: int


class LabReport(Strict):
    date: date
    test: str
    supports: str


class LedgerCopy(Strict):
    bill_no: str
    total: int
    source: str


class Claim(Strict):
    claim_id: str
    submitted_on: date
    patient: Patient
    policy: Policy
    hospital: Hospital
    admission_form: AdmissionForm
    discharge_summary: DischargeSummary
    bill: Bill
    medicine_record: list[MedicineEntry]
    nursing_chart: list[NursingEntry]
    lab_reports: list[LabReport]
    hospital_ledger_copy: LedgerCopy
    claimed_amount: int
    sample_marker: str

    @property
    def stay_days(self) -> int:
        d = self.discharge_summary
        return (d.discharged_on - d.admitted_on).days


class Evidence(Strict):
    """Points at one exact place in the claim, for example 'bill.total'."""
    path: str
    value: Any


class Turn(Strict):
    """One message in the agents' conversation. It holds what an agent said, not hidden reasoning."""
    speaker: Literal["Detective", "Network", "Second check", "Defender", "Judge"]
    to: str
    text: str
    by: Literal["rule", "ai"]
    evidence: list[Evidence] = []
    outcome: str = ""


class Finding(Strict):
    """Something that does not add up. It is a question, not an accusation."""
    code: str
    summary: str
    evidence: list[Evidence]
    found_by: Literal["rule", "ai"] = "rule"
    needs: str = ""  # the one document that would settle it
