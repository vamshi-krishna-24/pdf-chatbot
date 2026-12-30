"""Generate sample PDFs for the demo: typed PDFs + simulated scans.

A 'scanned' PDF is created by rendering text to an image and embedding only
the image — no text layer — so ingest_pdf is forced down the OCR path.
"""
from __future__ import annotations

import io
from pathlib import Path

import fitz
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "sample_docs"
OUT.mkdir(exist_ok=True)

DOCS = {
    "typed_notice.pdf": [
        "PUBLIC NOTICE — MUNICIPAL DEVELOPMENT AUTHORITY",
        "Document No: MDA/2023/0147    Date: 12 March 2023",
        "SUBJECT: Revised building permit fees for residential zones",
        "Pursuant to Section 42 of the Urban Development Act, the Municipal "
        "Development Authority hereby revises the building permit fee schedule "
        "effective 1 April 2023. Residential permits in Zone A will increase "
        "from INR 1,200 to INR 1,450 per square metre of covered area. "
        "Commercial permits remain unchanged at INR 2,800 per square metre. "
        "All pending applications submitted before 1 April 2023 shall be "
        "processed under the previous fee structure.",
        "Applications must be filed through the e-Seva portal or at the "
        "counter of the District Planning Office, Room 204, between 10:00 and "
        "16:00 on working days. Queries may be directed to the Help Desk at "
        "extension 4417.",
        "Signed, R. Venkatesh, Secretary, Municipal Development Authority.",
    ],
    "typed_water_report.pdf": [
        "ANNUAL WATER QUALITY REPORT — FISCAL YEAR 2022-23",
        "Published by the State Pollution Control Board, Region 4.",
        "The annual monitoring program covered 148 sampling stations across "
        "the district. Of these, 132 stations (89.2%) recorded parameters "
        "within permissible limits as defined under IS 10500:2012. "
        "Elevated turbidity was observed at 9 stations along the eastern "
        "canal during the monsoon months of July and August.",
        "Borewell samples from Blocks C and D showed nitrate concentrations "
        "exceeding the 45 mg/L threshold in 14% of samples, prompting advisory "
        "notices to local gram panchayats. Recommendations include quarterly "
        "testing of private wells within 500 metres of agricultural drainage.",
        "Total monitoring expenditure for the year was INR 24.6 lakh, funded "
        "jointly by the State Pollution Control Board and the District "
        "Rural Development Agency.",
    ],
    "scan_budget_circular.pdf": [
        "CIRCULAR No. FIN/2023/C-09",
        "Finance Department, Government Secretariat",
        "Date: 5 June 2023    To: All Drawing and Disbursing Officers",
        "SUBJECT: Revised guidelines for contingency expenditure during the "
        "financial year 2023-24.",
        "Contingency grants sanctioned under Budget Head 2245 may now be "
        "utilised for emergency repairs to district roads and public "
        "infrastructure without prior referral to the Finance Committee, "
        "subject to a per-incident ceiling of INR 2,00,000. Expenditures "
        "exceeding this ceiling require countersignature of the District "
        "Collector within seven working days.",
        "All DDOs must reconcile contingency draws in the monthly accounts "
        "furnished to the Accountant General by the 10th of the following "
        "month. Unreconciled balances beyond two quarters will be recovered "
        "from subsequent grants.",
        "This circular supersedes Circular No. FIN/2021/C-22 dated 14 "
        "September 2021.",
    ],
    "scan_health_advisory.pdf": [
        "STATE HEALTH DEPARTMENT — ADVISORY",
        "Ref: HD/EPI/2023/118    Dated: 22 August 2023",
        "SUBJECT: Seasonal influenza vaccination drive — Phase II",
        "The Department of Health & Family Welfare announces Phase II of the "
        "free influenza vaccination programme targeting citizens above 60 "
        "years and individuals with chronic comorbidities. Vaccination "
        "camps will operate at all government primary health centres and "
        "district hospitals from 1 September to 30 November 2023.",
        "Beneficiaries must carry a government photo identity card and, where "
        "applicable, a medical certificate for comorbidity. Each session "
        "administers a single 0.5 ml intramuscular dose of the quadrivalent "
        "influenza vaccine.",
        "Adverse events, if any, are to be reported within 24 hours through "
        "the District Immunisation Officer. Cold-chain integrity will be "
        "audited fortnightly by the State Drug Controller.",
    ],
}


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=font) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def make_typed_pdf(name: str, paragraphs: list[str]) -> None:
    doc = fitz.open()
    page = doc.new_page()
    y = 60
    for para in paragraphs:
        page.insert_text((60, y), para, fontsize=11, fontname="helv")
        y += 90
        if y > 780:
            page = doc.new_page()
            y = 60
    doc.save(OUT / name)
    doc.close()


def make_scanned_pdf(name: str, paragraphs: list[str]) -> None:
    """Render the text into an image, then embed that image in a fresh PDF
    with no text layer — indistinguishable from a real scan to the pipeline."""
    font = ImageFont.truetype("arial.ttf", 22)
    img = Image.new("RGB", (1650, 2339), "white")  # ~200 DPI A4
    draw = ImageDraw.Draw(img)
    y = 140
    for para in paragraphs:
        for line in _wrap(draw, para, font, 1450):
            draw.text((90, y), line, fill="black", font=font)
            y += 38
        y += 34
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4 points
    page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(OUT / name)
    doc.close()


if __name__ == "__main__":
    for name, paras in DOCS.items():
        if name.startswith("typed"):
            make_typed_pdf(name, paras)
        else:
            make_scanned_pdf(name, paras)
        print(f"wrote {name}")
