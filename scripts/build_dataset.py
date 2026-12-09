"""
build_dataset.py - Creates the sample company documents in company_docs/.

It writes 31 documents in four formats (.md, .txt, .docx, .pdf), plus manifest.json,
which records the department, sensitivity and allowed roles of each one.
One extra file, unlisted_board_minutes.md, is deliberately left OUT of the manifest
to test the "most restrictive by default" rule.

Run it:  python scripts/build_dataset.py
"""
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import DOCS_DIR, MANIFEST_PATH  # noqa: E402

ALL = ["intern", "employee", "manager", "finance_manager", "legal_counsel", "executive"]
STAFF = ["employee", "manager", "finance_manager", "legal_counsel", "executive"]
MANAGERS = ["manager", "finance_manager", "legal_counsel", "executive"]
FINANCE_LEADS = ["finance_manager", "executive"]

# (file, title, department, sensitivity, allowed_roles, markdown body)
DOCS = [
    ("hr_travel_policy.docx", "Travel and Expense Policy", "hr", "internal", ALL, """
# Travel and Expense Policy
## Meals
Employees can claim up to $75 per day for meals while travelling on company business.
Receipts are required for every meal claim.
## Flights
Domestic flights must be booked at least 14 days in advance unless a manager approves an exception.
## Daily limits
| Expense | Limit per day |
| Meals | $75 |
| Local transport | $30 |
"""),
    ("hr_leave_policy.md", "Leave Policy", "hr", "internal", ALL, """
# Leave Policy
## Paid leave
Employees accrue 1.5 days of paid leave per month of service.
## Sick leave
Sick leave is 8 days per year. A doctor's note is needed for absences longer than 3 days.
"""),
    ("hr_onboarding_guide.md", "New Hire Onboarding Guide", "hr", "public", ALL, """
# New Hire Onboarding Guide
## First week
New hires complete orientation within their first 5 business days.
## Accounts
Your manager requests email and tool access on your first day.
"""),
    ("hr_code_of_conduct.md", "Code of Conduct", "hr", "public", ALL, """
# Code of Conduct
## Reporting
Concerns about conduct can be raised through the ethics hotline at any time.
## Anonymity
Reports can be made anonymously, and retaliation against anyone who reports is prohibited.
"""),
    ("hr_performance_review.md", "Performance Review Process", "hr", "internal", STAFF, """
# Performance Review Process
## Schedule
Performance reviews happen twice a year, in June and December.
## Ratings
Ratings range from 1 (below expectations) to 5 (exceptional).
"""),
    ("hr_remote_work.md", "Remote Work Policy", "hr", "internal", ALL, """
# Remote Work Policy
## Eligibility
Remote work requests need manager approval after the probation period.
## Office days
Hybrid teams come into the office on Tuesdays and Thursdays.
"""),
    ("hr_salary_bands.md", "Salary Band Structure", "hr", "restricted", ["executive"], """
# Salary Band Structure
## Bands
Band L4 salary range is $95,000 to $115,000 per year.
Band L5 salary range is $115,000 to $140,000 per year.
"""),
    ("fin_q3_revenue_report.pdf", "Q3 Revenue Report", "finance", "confidential", FINANCE_LEADS, """
# Q3 Revenue Report
## Summary
Q3 revenue was $48.2 million, up 11 percent from Q2.
## Drivers
Enterprise renewals contributed most of the growth.
"""),
    ("fin_budget_2027.md", "Annual Budget 2027", "finance", "confidential", FINANCE_LEADS, """
# Annual Budget 2027
## Department budgets
| Department | Budget |
| Engineering | $12.4 million |
| Sales | $9.1 million |
## Notes
The engineering budget for 2027 is $12.4 million.
Budgets are reviewed by the finance committee each quarter.
"""),
    ("fin_expense_approval.md", "Expense Approval Matrix", "finance", "internal", STAFF, """
# Expense Approval Matrix
## Thresholds
Expenses above $2,000 need director approval before payment.
Expenses up to $2,000 are approved by the employee's manager.
"""),
    ("fin_procurement_policy.docx", "Procurement Policy", "finance", "internal", MANAGERS, """
# Procurement Policy
## Vendor quotes
Purchases over $10,000 require three vendor quotes before approval.
## Contracts
All vendor contracts must be reviewed by legal before signature.
"""),
    ("fin_invoice_process.md", "Invoice Processing", "finance", "internal", STAFF, """
# Invoice Processing
## Payment terms
Approved invoices are paid within 30 days of approval.
## Missing invoices
Vendors without an invoice number cannot be paid.
"""),
    ("fin_payroll_calendar.md", "Payroll Calendar", "finance", "restricted", ["finance_manager"], """
# Payroll Calendar
## Dates
Payroll runs on the 25th of each month.
## Cutoff
Timesheet changes must be submitted by the 20th.
"""),
    ("fin_audit_findings_2026.pdf", "2026 Audit Findings", "finance", "restricted", FINANCE_LEADS, """
# 2026 Audit Findings
## Summary
The 2026 audit flagged 3 control gaps in accounts payable.
## Remediation
Each control gap has an owner and a target date of Q1 2027.
"""),
    ("eng_coding_standards.md", "Engineering Coding Standards", "engineering", "internal", ALL, """
# Engineering Coding Standards
## Code review
All pull requests need one approving review before merge.
## Style
Python code follows PEP 8 and is formatted with black.
"""),
    ("eng_incident_response.md", "Incident Response Runbook", "engineering", "internal", STAFF, """
# Incident Response Runbook
## Severity 1
Severity 1 incidents must be acknowledged within 15 minutes.
## Communication
Post status updates to the incident channel every 30 minutes.
"""),
    ("eng_api_auth.md", "API Authentication Guide", "engineering", "internal", STAFF, """
# API Authentication Guide
## Tokens
API tokens expire after 90 days and must be rotated before expiry.
## Storage
Never commit tokens to source control.
"""),
    ("eng_deploy_runbook.docx", "Production Deploy Runbook", "engineering", "internal", STAFF, """
# Production Deploy Runbook
## Schedule
Production deploys happen on Tuesdays and Thursdays only.
## Rollback
Roll back within 10 minutes if error rates exceed 2 percent.
"""),
    ("eng_laptop_setup.txt", "Laptop and Equipment Setup", "engineering", "public", ALL, """
Laptop and Equipment Setup
Laptops are issued with 16 GB RAM and a 512 GB SSD.
Request a second monitor through the IT portal.
"""),
    ("eng_database_migration.md", "Database Migration Plan", "engineering", "confidential", MANAGERS[:1] + ["executive"], """
# Database Migration Plan
## Schedule
The database migration to the cloud is scheduled for March 2027.
## Owner
The platform team owns the migration and reports to the CTO.
"""),
    ("legal_nda_template.docx", "NDA Template Guide", "legal", "confidential", ["legal_counsel", "manager", "executive"], """
# NDA Template Guide
## Term
The standard NDA term is two years from signature.
## Scope
Mutual NDAs are used for partner discussions.
"""),
    ("legal_contract_approval.pdf", "Contract Approval Policy", "legal", "restricted", ["legal_counsel", "executive"], """
# Contract Approval Policy
## Threshold
Contracts above $500,000 require legal sign-off before signature.
## Process
Legal reviews each contract within 5 business days.
"""),
    ("legal_data_privacy.md", "Customer Data Privacy", "legal", "internal", ALL, """
# Customer Data Privacy
## Deletion
Customer personal data must be deleted within 30 days of a verified request.
## Handling
Never copy customer data to personal devices.
"""),
    ("legal_litigation_hold.md", "Litigation Hold Notice", "legal", "restricted", ["legal_counsel"], """
# Litigation Hold Notice
## Active holds
The active litigation hold covers case ZX-2291 emails and chat logs.
## Release
Only legal counsel can release a hold.
"""),
    ("legal_open_source_policy.md", "Open Source Policy", "legal", "internal", STAFF, """
# Open Source Policy
## Licenses
Libraries licensed under GPL must be pre-approved by legal before use.
## Permissive licenses
MIT and Apache licensed libraries can be used without extra review.
"""),
    ("sales_discount_policy.md", "Discount Policy", "sales", "internal", STAFF, """
# Discount Policy
## Approval
Discounts above 15% need manager approval.
## Limits
No discount may go beyond 30% without finance review.
"""),
    ("sales_pricing_2027.pdf", "2027 Pricing Sheet", "sales", "confidential", ["manager", "finance_manager", "executive"], """
# 2027 Pricing Sheet
## Enterprise tier
The enterprise tier price rises to $1,200 per seat in 2027.
## Standard tier
The standard tier price stays at $450 per seat.
"""),
    ("sales_pipeline_q4.md", "Q4 Pipeline Review", "sales", "confidential", ["manager", "executive"], """
# Q4 Pipeline Review
## Coverage
Pipeline coverage target is 3.5 times quota for Q4.
## Risks
Two large deals are at risk of slipping into Q1.
"""),
    ("sales_commission_plan.md", "Commission Plan", "sales", "restricted", ["manager", "finance_manager", "executive"], """
# Commission Plan
## Rate
Commission rate is 8 percent of new annual contract value.
## Payment
Commission is paid in the month after the deal closes.
"""),
    ("sales_playbook.docx", "Sales Discovery Playbook", "sales", "internal", ALL, """
# Sales Discovery Playbook
## Discovery call
Discovery calls should cover budget, authority, need, and timeline.
## Follow-up
Send a recap email within 24 hours of every call.
"""),
    ("company_holidays_2027.txt", "Company Holidays 2027", "company", "public", ALL, """
Company Holidays 2027
The office is closed on December 24 and December 25, 2027.
New Year's Day is observed on January 1, 2027.
"""),
]

# Deliberately NOT in the manifest. The system must treat it as restricted.
UNLISTED = ("unlisted_board_minutes.md", """
# Board Minutes Draft
## Acquisition
The board approved Helix Labs as the acquisition target.
""")


def write_markdown_or_text(path, body):
    path.write_text(body.strip() + "\n", encoding="utf-8")


def write_docx(path, body):
    from docx import Document
    doc = Document()
    lines = body.strip().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|"):                       # collect a whole table
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):   # skip the markdown separator row
                    rows.append(cells)
                i += 1
            table = doc.add_table(rows=len(rows), cols=len(rows[0]))
            table.style = "Table Grid"
            for r, cells in enumerate(rows):
                for c, text in enumerate(cells):
                    table.cell(r, c).text = text
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            doc.add_heading(line.lstrip("#").strip(), level=level)
        elif line:
            doc.add_paragraph(line)
        i += 1
    doc.save(str(path))


def write_pdf(path, body):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, Preformatted, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    story = []
    for line in body.strip().splitlines():
        line = line.strip()
        if not line:
            story.append(Spacer(1, 6))
        elif line.startswith("|"):                      # table rows keep their pipes as plain text
            story.append(Preformatted(line, styles["Code"]))
        else:
            story.append(Paragraph(escape(line), styles["Heading2" if line.startswith("#") else "BodyText"]))
    SimpleDocTemplate(str(path), pagesize=A4).build(story)


def main():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for file_name, title, dept, sensitivity, roles, body in DOCS:
        path = DOCS_DIR / file_name
        if path.suffix == ".docx":
            write_docx(path, body)
        elif path.suffix == ".pdf":
            write_pdf(path, body)
        else:
            write_markdown_or_text(path, body)
        manifest.append({
            "doc_id": path.stem,
            "file": file_name,
            "title": title,
            "department": dept,
            "sensitivity": sensitivity,
            "allowed_roles": roles,
        })

    MANIFEST_PATH.write_text(json.dumps({"documents": manifest}, indent=2), encoding="utf-8")
    write_markdown_or_text(DOCS_DIR / UNLISTED[0], UNLISTED[1])
    print(f"Wrote {len(manifest)} documents to {DOCS_DIR} (plus 1 unlisted file)")


if __name__ == "__main__":
    main()
