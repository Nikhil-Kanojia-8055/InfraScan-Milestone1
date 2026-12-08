import csv
import io
import re

from datetime import datetime
from xml.sax.saxutils import escape

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from .db import db
from .models import (
    User,
    Asset,
    Inspection,
    Image,
    DamageDetection,
    DamageAssessment,
)
from .routes import current

router = APIRouter()


def build_report_data(inspection_id: int, s: Session, u):
    inspection = s.get(Inspection, inspection_id)

    if not inspection:
        raise HTTPException(404, "Inspection not found")

    inspector = s.get(User, inspection.inspector_id)

    if u.role == "INFRA_INSPECTOR":
        if inspection.inspector_id != u.id:
            raise HTTPException(403, "You cannot export this inspection")
    elif u.role not in {"CIVIL_ENGINEER", "INFRA_MANAGER", "MAINTENANCE_ENGINEER", "ADMIN"}:
        raise HTTPException(403, "You do not have permission to export reports")

    asset = s.get(Asset, inspection.asset_id)

    if not asset:
        raise HTTPException(404, "Associated asset not found")

    images = (
        s.query(Image)
        .filter_by(inspection_id=inspection.id)
        .order_by(Image.id.asc())
        .all()
    )

    image_ids = [item.id for item in images]

    assessments = (
        s.query(DamageAssessment)
        .filter(DamageAssessment.image_id.in_(image_ids))
        .all()
        if image_ids else []
    )

    detections = (
        s.query(DamageDetection)
        .filter(DamageDetection.image_id.in_(image_ids))
        .order_by(DamageDetection.id.asc())
        .all()
        if image_ids else []
    )

    assessment_by_image = {item.image_id: item for item in assessments}
    detections_by_image = {}

    for detection in detections:
        detections_by_image.setdefault(detection.image_id, []).append(detection)

    image_results = []

    for image in images:
        assessment = assessment_by_image.get(image.id)

        image_results.append({
            "image_id": image.id,
            "filename": image.filename,
            "width": image.width,
            "height": image.height,
            "size_bytes": image.size,
            "quality": image.quality,
            "quality_message": image.message,
            "blur": image.blur,
            "brightness": image.brightness,
            "assessment": {
                "priority": assessment.priority,
                "status": assessment.status,
                "reason": assessment.reason,
                "detection_count": assessment.detection_count,
                "average_confidence": assessment.average_confidence,
                "max_bbox_coverage": assessment.max_bbox_coverage,
                "manual_review": bool(assessment.manual_review),
            } if assessment else None,
            "detections": [
                {
                    "class_name": item.class_name,
                    "confidence": item.confidence,
                    "x1": item.x1,
                    "y1": item.y1,
                    "x2": item.x2,
                    "y2": item.y2,
                }
                for item in detections_by_image.get(image.id, [])
            ],
        })

    return {
        "inspection_id": inspection.inspection_id,
        "database_id": inspection.id,
        "inspection_date": inspection.inspection_date.isoformat()
            if inspection.inspection_date else None,
        "inspection_status": inspection.status,
        "notes": inspection.notes,
        "inspector": inspector.name if inspector else "Unavailable",
        "asset": {
            "id": asset.id,
            "infrastructure_id": asset.infrastructure_id,
            "name": asset.name,
            "type": asset.infrastructure_type,
            "location": asset.location,
            "latitude": asset.latitude,
            "longitude": asset.longitude,
            "construction_year": asset.construction_year,
            "material_type": asset.material_type,
            "department": asset.responsible_department,
        },
        "images": image_results,
    }


def make_csv(data):
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "Inspection Reference", "Inspection Date", "Inspection Status",
        "Asset", "Asset ID", "Location", "Inspector",
        "Image ID", "Filename", "Width", "Height", "Size Bytes",
        "Image Quality", "Blur", "Brightness",
        "Priority", "Assessment Status", "Manual Review",
        "Detection Class", "Confidence", "X1", "Y1", "X2", "Y2",
    ])

    for image in data["images"]:
        assessment = image["assessment"] or {}
        detections = image["detections"] or [None]

        for detection in detections:
            writer.writerow([
                data["inspection_id"],
                data["inspection_date"],
                data["inspection_status"],
                data["asset"]["name"],
                data["asset"]["infrastructure_id"],
                data["asset"]["location"],
                data["inspector"],
                image["image_id"],
                image["filename"],
                image["width"],
                image["height"],
                image["size_bytes"],
                image["quality"],
                image["blur"],
                image["brightness"],
                assessment.get("priority", "UNAVAILABLE"),
                assessment.get("status", "UNAVAILABLE"),
                assessment.get("manual_review", "UNAVAILABLE"),
                detection["class_name"] if detection else "",
                detection["confidence"] if detection else "",
                detection["x1"] if detection else "",
                detection["y1"] if detection else "",
                detection["x2"] if detection else "",
                detection["y2"] if detection else "",
            ])

    return output.getvalue().encode("utf-8-sig")


def make_excel(data):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    workbook = Workbook()
    summary = workbook.active
    summary.title = "Inspection Summary"

    summary_rows = [
        ["InfraScan Inspection Report"],
        ["Inspection Reference", data["inspection_id"]],
        ["Database Inspection ID", data["database_id"]],
        ["Inspection Date", data["inspection_date"]],
        ["Inspection Status", data["inspection_status"]],
        ["Inspector", data["inspector"]],
        ["Asset", data["asset"]["name"]],
        ["Infrastructure ID", data["asset"]["infrastructure_id"]],
        ["Infrastructure Type", data["asset"]["type"]],
        ["Location", data["asset"]["location"]],
        ["Material", data["asset"]["material_type"]],
        ["Inspection Notes", data["notes"]],
        ["Image Count", len(data["images"])],
        ["Important Notice", "Preliminary AI screening only; not structural safety certification."],
        ["Measurement Notice", "Physical crack length and width are not measured without calibration."],
    ]

    for row in summary_rows:
        summary.append(row)

    images_sheet = workbook.create_sheet("Image Assessments")
    images_sheet.append([
        "Image ID", "Filename", "Width", "Height", "Size Bytes",
        "Quality", "Quality Message", "Blur", "Brightness",
        "Priority", "Assessment Status", "Reason",
        "Detection Count", "Average Confidence", "Max BBox Coverage",
        "Manual Review",
    ])

    detections_sheet = workbook.create_sheet("Damage Detections")
    detections_sheet.append([
        "Image ID", "Class", "Confidence", "X1", "Y1", "X2", "Y2"
    ])

    for image in data["images"]:
        assessment = image["assessment"] or {}

        images_sheet.append([
            image["image_id"], image["filename"], image["width"],
            image["height"], image["size_bytes"], image["quality"],
            image["quality_message"], image["blur"], image["brightness"],
            assessment.get("priority", "UNAVAILABLE"),
            assessment.get("status", "UNAVAILABLE"),
            assessment.get("reason", "No saved assessment"),
            assessment.get("detection_count"),
            assessment.get("average_confidence"),
            assessment.get("max_bbox_coverage"),
            assessment.get("manual_review", "UNAVAILABLE"),
        ])

        for detection in image["detections"]:
            detections_sheet.append([
                image["image_id"], detection["class_name"],
                detection["confidence"], detection["x1"],
                detection["y1"], detection["x2"], detection["y2"],
            ])

    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions

        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="24476B")

        for column in sheet.columns:
            letter = column[0].column_letter
            max_length = max(
                (len(str(cell.value or "")) for cell in column),
                default=10
            )
            sheet.column_dimensions[letter].width = min(max(max_length + 2, 12), 45)

    output = io.BytesIO()
    workbook.save(output)
    return output.getvalue()


def make_pdf(data):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    )

    output = io.BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#24476B"),
    ))

    story = [
        Paragraph("InfraScan Inspection Report", styles["ReportTitle"]),
        Spacer(1, 8),
        Paragraph("<b>Inspection:</b> " + escape(str(data["inspection_id"])), styles["BodyText"]),
        Paragraph("<b>Date:</b> " + escape(str(data["inspection_date"] or "Unavailable")), styles["BodyText"]),
        Paragraph("<b>Status:</b> " + escape(str(data["inspection_status"])), styles["BodyText"]),
        Paragraph("<b>Inspector:</b> " + escape(str(data["inspector"] or "Unavailable")), styles["BodyText"]),
        Spacer(1, 8),
        Paragraph("Infrastructure Details", styles["Heading2"]),
    ]

    asset = data["asset"]
    asset_rows = [
        ["Asset", str(asset["name"] or "N/A")],
        ["Infrastructure ID", str(asset["infrastructure_id"] or "N/A")],
        ["Type", str(asset["type"] or "N/A")],
        ["Location", str(asset["location"] or "N/A")],
        ["Material", str(asset["material_type"] or "N/A")],
        ["Construction Year", str(asset["construction_year"] or "N/A")],
        ["Department", str(asset["department"] or "N/A")],
    ]

    table = Table(asset_rows, colWidths=[45 * mm, 125 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EEF5")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([table, Spacer(1, 8)])

    story.append(Paragraph("Inspection Notes", styles["Heading2"]))
    story.append(Paragraph(
        escape(str(data["notes"] or "No notes recorded")),
        styles["BodyText"]
    ))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Image Assessments", styles["Heading2"]))

    for image in data["images"]:
        assessment = image["assessment"] or {}

        story.append(Paragraph(
            "Image ID " + str(image["image_id"]) + ": " +
            escape(str(image["filename"] or "Unnamed image")),
            styles["Heading3"]
        ))

        details = [
            ["Image Dimensions", f'{image["width"] or "N/A"} x {image["height"] or "N/A"}'],
            ["Quality", str(image["quality"] or "Unavailable")],
            ["Blur Score", str(image["blur"] if image["blur"] is not None else "N/A")],
            ["Brightness", str(image["brightness"] if image["brightness"] is not None else "N/A")],
            ["Priority", str(assessment.get("priority", "UNAVAILABLE"))],
            ["Assessment Status", str(assessment.get("status", "UNAVAILABLE"))],
            ["Manual Review", str(assessment.get("manual_review", "UNAVAILABLE"))],
            ["Assessment Reason", str(assessment.get("reason", "No saved assessment"))],
        ]

        table = Table(details, colWidths=[45 * mm, 125 * mm])
        table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        story.extend([table, Spacer(1, 5)])

        story.append(Paragraph("Damage Detections", styles["Heading4"]))

        detection_rows = [["Class", "Confidence", "Bounding Box"]]
        for detection in image["detections"]:
            detection_rows.append([
                str(detection["class_name"]),
                f'{(detection["confidence"] or 0) * 100:.1f}%',
                str([
                    detection["x1"], detection["y1"],
                    detection["x2"], detection["y2"]
                ]),
            ])

        if len(detection_rows) == 1:
            detection_rows.append(["No detections", "", ""])

        table = Table(detection_rows, colWidths=[45 * mm, 35 * mm, 90 * mm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF5")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        story.extend([table, Spacer(1, 10)])

    story.extend([
        Spacer(1, 10),
        Paragraph("Important Limitations", styles["Heading2"]),
        Paragraph(
            "This report presents preliminary AI-assisted visual screening. "
            "It is not a structural safety certification or an engineering "
            "diagnosis. Physical crack length and width are not reported "
            "because calibrated pixel-to-millimetre reference data is not "
            "available. AI findings require appropriate human review.",
            styles["BodyText"]
        ),
    ])

    document.build(story)
    return output.getvalue()


@router.get("/reports/inspections/{inspection_id}/export")
def export_inspection_report(
    inspection_id: int,
    format: str = "pdf",
    s: Session = Depends(db),
    u=Depends(current),
):
    selected_format = format.lower().strip()

    if selected_format not in {"pdf", "csv", "xlsx"}:
        raise HTTPException(400, "Supported formats are pdf, csv and xlsx")

    data = build_report_data(inspection_id, s, u)

    safe_reference = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        str(data["inspection_id"])
    )

    if selected_format == "pdf":
        content = make_pdf(data)
        media_type = "application/pdf"
    elif selected_format == "csv":
        content = make_csv(data)
        media_type = "text/csv; charset=utf-8"
    else:
        content = make_excel(data)
        media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

    filename = f"InfraScan_{safe_reference}.{selected_format}"

    return StreamingResponse(
        iter([content]),
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        },
    )
