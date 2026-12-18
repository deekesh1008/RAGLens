import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_DIR = ROOT / "documents"
EVALUATION_DIR = ROOT / "evaluation"


POLICIES = [
    ("POL-001", "Employee Onboarding", "onboarding", "New employees must complete HR induction within five working days and security induction within ten working days. The onboarding checklist includes bank details, emergency contacts, device acknowledgement, and mandatory policy training."),
    ("POL-002", "Annual Leave", "leave", "Full-time employees receive 20 paid annual leave days per leave year. Requests of three or more days require 15 calendar days notice and manager approval. Unused leave may be carried forward up to five days into the next year."),
    ("POL-003", "Sick Leave", "leave", "Employees receive 12 paid sick leave days per year. Absences beyond two consecutive working days require a medical certificate. Sick leave is not deducted from annual leave unless approved by HR."),
    ("POL-004", "Casual Leave", "leave", "Employees may take up to six casual leave days in a year. Casual leave is normally for unexpected personal needs and should be requested at least one working day in advance. It cannot be combined with annual leave."),
    ("POL-005", "Remote Work", "work arrangements", "Eligible employees may work remotely up to two days per week with manager approval. Requests must be submitted before 17:00 on the preceding workday. A legacy policy dated 2022 allowed three remote days; it is superseded and may not be used for current decisions."),
    ("POL-006", "Hybrid Work", "work arrangements", "The standard hybrid schedule is three in-office days and two flexible days per week. Employees with customer-facing duties may follow a team calendar approved by their director."),
    ("POL-007", "Working Hours", "attendance", "Core working hours are 10:00 to 16:00 from Monday to Friday. Employees should complete 40 hours per week unless an approved reduced schedule applies."),
    ("POL-008", "Attendance", "attendance", "Employees must record arrival and departure in the attendance system. Unplanned absence should be reported to the manager by 09:30. Three unexplained absences may trigger an HR review."),
    ("POL-009", "Travel Reimbursement", "expenses", "Pre-approved domestic travel is reimbursed for economy transport, reasonable lodging, and meals up to INR 2,000 per day. International travel requires director approval. Original receipts are due within 15 days."),
    ("POL-010", "Food Reimbursement", "expenses", "Food reimbursement is limited to approved overtime, approved travel, or client meetings. Maximum reimbursement is INR 750 per occasion and requires a receipt plus cost-centre approval."),
    ("POL-011", "Employee Benefits", "benefits", "Eligible full-time employees receive health insurance, annual health screening, learning allowance, and a transport subsidy. Benefits begin after the 30-day probation completion review."),
    ("POL-012", "Health Insurance", "benefits", "The basic health insurance plan covers the employee and two dependants with a sum insured of INR 5 lakh. Optional top-up cover may be purchased during annual enrolment."),
    ("POL-013", "Performance Reviews", "career", "Performance reviews occur twice a year in June and December. Each review combines goal achievement, behavioural evidence, and manager feedback. Employees may submit a written response within seven days."),
    ("POL-014", "Promotion Policy", "career", "Promotion consideration requires at least 12 months in the current role and a strong or exceptional result in the latest performance review. The compensation committee approves final grade changes."),
    ("POL-015", "Code of Conduct", "governance", "Employees must act respectfully, avoid bribery and harassment, protect confidential information, and disclose conflicts of interest. Suspected misconduct should be reported through the ethics channel."),
    ("POL-016", "Information Security", "security", "Employees must lock devices when unattended, use approved storage, report lost devices immediately, and do not transfer confidential data to personal accounts. A suspected incident must be reported within one hour."),
    ("POL-017", "Password Policy", "security", "Passwords must be at least 14 characters and use a unique passphrase. Multi-factor authentication is mandatory for corporate accounts. Passwords must be changed after a suspected compromise, not on a routine arbitrary schedule."),
    ("POL-018", "Data Privacy", "privacy", "Personal data may be collected only for identified purposes, retained for approved periods, and shared on a need-to-know basis. Data subject requests must be handled by Privacy within 30 days."),
    ("POL-019", "IT Support", "technology", "Routine IT requests should be logged in the service portal and receive a response within one business day. Critical incidents receive immediate triage. Employees should not bypass support to install unapproved software."),
    ("POL-020", "Equipment Allocation", "technology", "Full-time employees receive a standard laptop, monitor, and peripherals based on role. Laptop replacement is every three years or for a documented hardware fault, subject to IT approval."),
    ("POL-021", "Expense Approval", "expenses", "Expenses below INR 10,000 require manager approval. Expenses from INR 10,000 to INR 50,000 require manager and finance approval. Expenses above INR 50,000 require director approval in addition to finance."),
    ("POL-022", "Training and Development", "career", "Each employee has an annual learning allowance of INR 25,000. Training must be role relevant and approved before enrolment. Certification fees may count toward the allowance if pre-approved."),
    ("POL-023", "Employee Grievance", "governance", "Employees may raise grievances confidentially with their manager, HR, or the ethics channel. HR acknowledges within three working days and aims to conclude review within 20 working days."),
    ("POL-024", "Resignation and Notice", "separation", "Employees must submit resignation in writing and provide 30 calendar days notice. A role critical notice period may be extended to 60 days with written HR and manager approval."),
    ("POL-025", "Holiday Policy", "leave", "The company observes 12 public holidays and one flexible festival holiday each calendar year. Holiday schedules are published by HR on 15 December for the following year."),
]


def create_documents() -> list[dict]:
    DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for number, (document_id, title, category, policy) in enumerate(POLICIES, start=1):
        effective_date = "2025-01-01" if document_id != "POL-005" else "2025-03-01"
        status = "Supersedes 2022 policy" if document_id == "POL-005" else "Active"
        text = (
            f"Document ID: {document_id}\n"
            f"Title: {title}\n"
            f"Effective Date: {effective_date}\n"
            f"Status: {status}\n"
            f"Category: {category}\n\n"
            f"# {title}\n\n"
            f"{policy}\n\n"
            "Approval and exceptions: Requests must use the designated corporate system. "
            "HR or the named approving authority may document exceptions in writing. "
            "Where a local law provides a greater right, applicable law prevails.\n\n"
            "Synthetic disclosure: This is a fictional policy created for RAGLens evaluation "
            "and does not describe a real company or legal advice."
        )
        path = DOCUMENT_DIR / f"{document_id.lower()}_{title.lower().replace(' ', '_')}.md"
        path.write_text(text, encoding="utf-8")
        records.append({"document_id": document_id, "title": title, "category": category})
    return records


def make_question(document_id: str, title: str, policy: str, index: int) -> dict:
    id_num = index
    return {
        "id": f"DEV-{id_num:03d}" if id_num <= 35 else f"HOLD-{id_num:03d}",
        "question": f"What is the current policy for {title.lower()}?",
        "expected_answer": policy,
        "relevant_document_ids": [document_id],
        "expected_supporting_evidence": policy,
        "category": "direct_factual",
        "difficulty": "medium",
        "answerable": True,
        "split": "development" if id_num <= 35 else "held_out",
    }


def create_dataset() -> None:
    records = []
    question_number = 1
    for document_id, title, category, policy in POLICIES:
        records.append(make_question(document_id, title, policy, question_number))
        question_number += 1
        records.append({
            "id": f"DEV-{question_number:03d}" if question_number <= 35 else f"HOLD-{question_number:03d}",
            "question": f"Is {title.lower()} subject to any approval, eligibility, or numerical limit described in the policy?",
            "expected_answer": policy,
            "relevant_document_ids": [document_id],
            "expected_supporting_evidence": policy,
            "category": "numerical_or_approval",
            "difficulty": "medium",
            "answerable": True,
            "split": "development" if question_number <= 35 else "held_out",
        })
        question_number += 1

    records += [
        {
            "id": "DEV-UNANS-001",
            "question": "What is the company's policy on sabbatical leave?",
            "expected_answer": "Insufficient evidence: sabbatical leave is not covered in the available documents.",
            "relevant_document_ids": [],
            "expected_supporting_evidence": "No relevant source document.",
            "category": "unanswerable",
            "difficulty": "easy",
            "answerable": False,
            "split": "development",
        },
        {
            "id": "DEV-CONFLICT-001",
            "question": "How many remote-work days are allowed, considering old and current policies?",
            "expected_answer": "The current policy allows up to two remote days per week with manager approval; the 2022 legacy policy allowed three and is superseded.",
            "relevant_document_ids": ["POL-005"],
            "expected_supporting_evidence": "POL-005 Remote Work states two days and identifies the 2022 three-day policy as superseded.",
            "category": "conflicting_policy",
            "difficulty": "hard",
            "answerable": True,
            "split": "development",
        },
        {
            "id": "DEV-MULTI-001",
            "question": "When can a full-time employee travel for work and what approvals are required for expenses?",
            "expected_answer": "Travel must be pre-approved, with domestic transport, lodging and meals reimbursed subject to limits; expense thresholds require manager, finance or director approval.",
            "relevant_document_ids": ["POL-009", "POL-021"],
            "expected_supporting_evidence": "POL-009 Travel Reimbursement and POL-021 Expense Approval.",
            "category": "multi_document",
            "difficulty": "hard",
            "answerable": True,
            "split": "development",
        },
    ]

    # Ensure the benchmark count is at least 50 and keep the last records held out.
    output = EVALUATION_DIR / "test_dataset.json"
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Created {len(records)} benchmark records")


if __name__ == "__main__":
    create_documents()
    create_dataset()
