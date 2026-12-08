
import os
import uuid
import cv2
import numpy as np

from functools import lru_cache
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session
from passlib.context import CryptContext
from jose import jwt, JWTError
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from ultralytics import YOLO

from .db import db
from .models import User, Asset, Inspection, Image, DamageDetection, DamageAssessment, AuditLog
from .xai import predict_with_eigencam
from .unet_inference import predict_unet


router = APIRouter()

pwd = CryptContext(schemes=["bcrypt"], deprecated="auto")
SECRET = os.getenv("JWT_SECRET", "dev-secret")
UP = os.getenv("UPLOAD_DIR", "/app/uploads")

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "/app/models/rdd2022_best.pt"
)


LOW_CONFIDENCE_REVIEW_THRESHOLD = 0.40

# Load the trained YOLO model only once
@lru_cache(maxsize=1)
def get_detector():
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"Trained model not found at {MODEL_PATH}"
        )

    return YOLO(MODEL_PATH)


def assess_damage_priority(detections, image_width=1024, image_height=768):
    """
    Preliminary road-damage screening.
    Not a structural safety certification.
    """

    if not detections:
        return {
            "priority": "INCONCLUSIVE",
            "status": "NO_DETECTIONS",
            "reason": "No damage objects detected. This does not prove the surface is damage-free.",
            "detection_count": 0,
            "average_confidence": 0.0,
            "max_bbox_coverage": 0.0,
            "detected_classes": [],
            "manual_review": True
        }

    high_classes = {"D10", "D40"}
    medium_classes = {"D00", "D01", "D11", "D20"}
    low_classes = {"D43", "D44"}

    reasons = []
    classes = set()
    total_confidence = 0.0
    max_coverage = 0.0
    priority = "LOW"
    manual_review = False

    image_area = max(1, image_width * image_height)

    for item in detections:
        class_name = item["class_name"]
        classes.add(class_name)
        total_confidence += item["confidence"]

        if item["confidence"] < LOW_CONFIDENCE_REVIEW_THRESHOLD:
            manual_review = True
            reasons.append(
                f"{class_name}: low confidence ({item['confidence']:.1%}); "
                "manual review required"
            )

        x1, y1, x2, y2 = item["bounding_box"]

        box_width = max(0.0, min(image_width, x2) - max(0.0, x1))
        box_height = max(0.0, min(image_height, y2) - max(0.0, y1))

        coverage = (box_width * box_height) / image_area
        max_coverage = max(max_coverage, coverage)

        if class_name in high_classes:
            priority = "HIGH"
            reasons.append(f"{class_name}: higher-priority damage category")

        elif class_name in medium_classes:
            if priority != "HIGH":
                priority = "MEDIUM"
            reasons.append(f"{class_name}: crack or surface deformation detected")

        elif class_name in low_classes:
            reasons.append(f"{class_name}: road marking damage detected")

        else:
            manual_review = True
            reasons.append(f"{class_name}: classification requires manual review")

    if max_coverage >= 0.15:
        priority = "HIGH"
        reasons.append("At least one detection covers 15% or more of the image")

    elif len(detections) >= 5 and priority == "LOW":
        priority = "MEDIUM"
        reasons.append("Five or more damage detections found")

    if manual_review:
        reasons.append("Manual inspection recommended")

    return {
        "priority": priority,
        "status": "PRELIMINARY",
        "reason": "; ".join(dict.fromkeys(reasons)),
        "detection_count": len(detections),
        "average_confidence": round(total_confidence / len(detections), 4),
        "max_bbox_coverage": round(max_coverage, 4),
        "detected_classes": sorted(classes),
        "manual_review": manual_review
    }



class Auth(BaseModel):
    name: str = "User"
    email: EmailStr
    password: str


class Login(BaseModel):
    email: EmailStr
    password: str
class UserRoleUpdate(BaseModel):
    role: str


class AssetIn(BaseModel):
    infrastructure_id: str
    name: str
    infrastructure_type: str
    location: str
    latitude: float | None = None
    longitude: float | None = None
    construction_year: int | None = None
    material_type: str | None = None
    responsible_department: str | None = None
    inspection_frequency: str | None = None
    maintenance_history: str | None = None


class InspIn(BaseModel):
    asset_id: int
    notes: str | None = None


def token(u):
    return jwt.encode(
        {"sub": str(u.id), "role": u.role},
        SECRET,
        algorithm="HS256"
    )


def user(t: str | None, s: Session):
    if not t:
        raise HTTPException(401, "Login required")

    try:
        uid = int(
            jwt.decode(
                t, SECRET, algorithms=["HS256"]
            )["sub"]
        )
    except (JWTError, ValueError, TypeError):
        raise HTTPException(401, "Invalid token")

    u = s.get(User, uid)

    if not u:
        raise HTTPException(401, "Invalid user")

    return u


bearer = HTTPBearer()


def current(
    c: HTTPAuthorizationCredentials = Depends(bearer),
    s: Session = Depends(db)
):
    return user(c.credentials, s)

# ---------------- ROLE-BASED AUTHORIZATION ----------------

def require_roles(*allowed_roles: str):
    """Allow access only to users whose database role is explicitly permitted."""
    def role_guard(u=Depends(current)):
        if u.role not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail="You do not have permission to access this resource."
            )
        return u

    return role_guard



# ---------------- AUTHENTICATION ----------------

@router.post("/auth/register")
def register(x: Auth, s: Session = Depends(db)):
    if s.query(User).filter_by(email=x.email).first():
        raise HTTPException(409, "Email exists")

    u = User(
        name=x.name,
        email=x.email,
        password=pwd.hash(x.password),
        role="INFRA_INSPECTOR"
    )

    s.add(u)
    s.commit()
    s.refresh(u)

    return {
        "id": u.id,
        "name": u.name,
        "email": u.email,
        "role": u.role
    }


@router.post("/auth/login")
def login(x: Login, s: Session = Depends(db)):
    u = s.query(User).filter_by(email=x.email).first()

    if not u or not pwd.verify(x.password, u.password):
        raise HTTPException(401, "Invalid credentials")

    return {
        "access_token": token(u),
        "token_type": "bearer"
    }


@router.get("/auth/me")
def me(u=Depends(current)):
    return {
        "id": u.id,
        "name": u.name,
        "email": u.email,
        "role": u.role
    }


# ---------------- ASSETS ----------------

@router.post("/assets")
def add_asset(
    x: AssetIn,
    s: Session = Depends(db),
    u=Depends(require_roles("ADMIN"))
):
    if s.query(Asset).filter_by(
        infrastructure_id=x.infrastructure_id
    ).first():
        raise HTTPException(409, "Infrastructure ID exists")

    a = Asset(**x.model_dump())

    s.add(a)
    s.commit()
    s.refresh(a)

    return {
        k: v for k, v in a.__dict__.items()
        if not k.startswith("_")
    }


@router.get("/assets")
def assets(
    s: Session = Depends(db),
    u=Depends(current)
):
    return [
        {
            k: v for k, v in a.__dict__.items()
            if not k.startswith("_")
        }
        for a in s.query(Asset).all()
    ]


# ---------------- INSPECTIONS ----------------

@router.post("/inspections")
def inspection(
    x: InspIn,
    s: Session = Depends(db),
    u=Depends(require_roles("INFRA_INSPECTOR"))
):
    if not s.get(Asset, x.asset_id):
        raise HTTPException(404, "Asset not found")

    i = Inspection(
        inspection_id="INSP-" + uuid.uuid4().hex[:10].upper(),
        asset_id=x.asset_id,
        inspector_id=u.id,
        notes=x.notes
    )

    s.add(i)
    s.commit()
    s.refresh(i)

    return {
        "id": i.id,
        "inspection_id": i.inspection_id,
        "asset_id": i.asset_id,
        "status": i.status
    }



@router.get("/inspections")
def get_inspections(
    s: Session = Depends(db),
    u=Depends(require_roles("INFRA_INSPECTOR", "CIVIL_ENGINEER", "INFRA_MANAGER", "MAINTENANCE_ENGINEER", "ADMIN"))
):
    query = s.query(Inspection)

    if u.role == "INFRA_INSPECTOR":
        query = query.filter_by(inspector_id=u.id)

    inspections = (
        query
        .order_by(Inspection.id.desc())
        .all()
    )

    return [
        {
            "id": item.id,
            "inspection_id": item.inspection_id,
            "asset_id": item.asset_id,
            "status": item.status,
            "notes": item.notes
        }
        for item in inspections
    ]

# ---------------- IMAGE UPLOAD + AI DETECTION ----------------

@router.post("/images/inspection/{inspection_id}/upload")
async def upload(
    inspection_id: int,
    file: UploadFile = File(...),
    s: Session = Depends(db),
    u=Depends(require_roles("INFRA_INSPECTOR"))
):
    # Find inspection
    i = s.get(Inspection, inspection_id)

    if not i:
        raise HTTPException(404, "Inspection not found")
    if i.inspector_id != u.id:
        raise HTTPException(403, "Not authorized for this inspection")

    # Validate file type
    if file.content_type not in {
        "image/jpeg",
        "image/png",
        "image/webp"
    }:
        raise HTTPException(
            400, "Use JPEG, PNG or WEBP"
        )

    # Read and validate file size
    data = await file.read()

    if not data:
        raise HTTPException(400, "Uploaded file is empty")

    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "Max 10 MB")

    # Generate safe file paths
    ext = os.path.splitext(file.filename or "")[1].lower()

    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        ext = ".jpg"

    key = uuid.uuid4().hex

    original_dir = os.path.join(UP, "original")
    processed_dir = os.path.join(UP, "processed")

    os.makedirs(original_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    op = os.path.join(original_dir, key + ext)
    pp = os.path.join(processed_dir, key + ".jpg")
    xp = os.path.join(processed_dir, key + "_eigencam.jpg")
    ump = os.path.join(processed_dir, key + "_unet_mask.png")
    uop = os.path.join(processed_dir, key + "_unet_overlay.jpg")

    # Save original image
    with open(op, "wb") as f:
        f.write(data)

    # Read image using OpenCV
    img = cv2.imread(op)

    if img is None:
        os.remove(op)
        raise HTTPException(400, "Invalid image")

    h, w = img.shape[:2]

    # Image quality checks
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )

    bright = float(np.mean(gray))
    reasons = []

    if w < 640 or h < 480:
        reasons.append("low resolution")

    if blur < 50:
        reasons.append("possibly blurry")

    if bright < 35:
        reasons.append("possibly dark")

    quality = "PASS" if not reasons else "REVIEW"

    message = (
        "; ".join(reasons)
        if reasons
        else "Image quality acceptable"
    )

    # Preprocess image for enhancement for task 2
    resized = cv2.resize(img, (1024, 768))

    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    l = cv2.createCLAHE(
        2.0, (8, 8)
    ).apply(l)

    enhanced = cv2.cvtColor(
        cv2.merge([l, a, b]),
        cv2.COLOR_LAB2BGR
    )

    # Run optional CFD U-Net crack segmentation
    segmentation = {
        "model": "CFD Small U-Net",
        "status": "unavailable",
        "message": "Segmentation could not be completed."
    }

    try:
        segmentation = predict_unet(enhanced, ump, uop)
    except Exception as e:
        print(f"U-Net segmentation error: {e}")

    # Run trained YOLO model on the preprocessed image
    try:
        detector = get_detector()

        result, xai_generated = predict_with_eigencam(
            detector,
            resized,
            xp,
            conf=0.25
        )

    except Exception as e:
        print(f"YOLO inference error: {e}")

        raise HTTPException(
            500,
            "AI damage detection failed. Check backend logs."
        )

    # Extract detection results
    detections = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())

            coordinates = [
                round(float(v), 2)
                for v in box.xyxy[0].tolist()
            ]

            detections.append({
                "class_id": class_id,
                "class_name": result.names[class_id],
                "confidence": round(confidence, 4),
                "bounding_box": coordinates
            })

    # Save image with AI bounding boxes
    annotated = result.plot()
        # Calculate preliminary damage priority
    severity_assessment = assess_damage_priority(
        detections,
        image_width=enhanced.shape[1],
        image_height=enhanced.shape[0]
    )

    if not cv2.imwrite(pp, annotated):
        raise HTTPException(
            500,
            "Could not save AI-processed image"
        )

    # Store image record using existing database model
    rec = Image(
        inspection_id=i.id,
        filename=file.filename,
        path=op,
        processed_path=pp,
        content_type=file.content_type,
        width=w,
        height=h,
        size=len(data),
        blur=blur,
        brightness=bright,
        quality=quality,
        message=message
    )

    s.add(rec)
    s.flush()

    # Permanently store the AI assessment for future comparison and analytics.
    s.add(DamageAssessment(
        image_id=rec.id,
        priority=severity_assessment["priority"],
        status=severity_assessment["status"],
        reason=severity_assessment["reason"],
        detection_count=severity_assessment["detection_count"],
        average_confidence=severity_assessment["average_confidence"],
        max_bbox_coverage=severity_assessment["max_bbox_coverage"],
        manual_review=1 if severity_assessment["manual_review"] else 0
    ))

    for item in detections:
        x1, y1, x2, y2 = item["bounding_box"]
        s.add(DamageDetection(
            image_id=rec.id,
            class_id=item["class_id"],
            class_name=item["class_name"],
            confidence=item["confidence"],
            x1=x1, y1=y1, x2=x2, y2=y2
        ))

    i.status = "IMAGE_UPLOADED"
    s.commit()
    s.refresh(rec)

    # Return image quality and AI prediction results
    return {
        "image_id": rec.id,
        "inspection_id": i.id,
        "quality": rec.quality,
        "message": rec.message,
        "blur_score": round(blur, 2),
        "brightness_score": round(bright, 2),
        "detection_count": len(detections),
        "detections": detections,
        "severity_assessment": severity_assessment,
        "original_url": "/media/original/" + key + ext,
        "processed_url": "/media/processed/" + key + ".jpg",
        "xai_url": "/media/processed/" + key + "_eigencam.jpg" if xai_generated else None,
        "segmentation": segmentation
    }





# ---------------- MILESTONE 3: HISTORY, MAPPING AND ANALYTICS ----------------

@router.get("/assets/map")
def asset_map(s: Session = Depends(db), u=Depends(current)):
    items = s.query(Asset).all()
    return [
        {
            "id": a.id,
            "infrastructure_id": a.infrastructure_id,
            "name": a.name,
            "infrastructure_type": a.infrastructure_type,
            "location": a.location,
            "latitude": a.latitude,
            "longitude": a.longitude
        }
        for a in items
        if a.latitude is not None and a.longitude is not None
    ]


@router.get("/assets/{asset_id}/history")
def asset_history(asset_id: int, s: Session = Depends(db), u=Depends(require_roles("INFRA_INSPECTOR", "CIVIL_ENGINEER", "INFRA_MANAGER", "MAINTENANCE_ENGINEER", "ADMIN"))):
    asset = s.get(Asset, asset_id)
    if not asset:
        raise HTTPException(404, "Asset not found")

    query = s.query(Inspection).filter_by(asset_id=asset_id)

    if u.role == "INFRA_INSPECTOR":
        query = query.filter_by(inspector_id=u.id)

    inspections = query.order_by(Inspection.inspection_date.desc()).all()
    output = []
    for inspection_item in inspections:
        image_items = s.query(Image).filter_by(inspection_id=inspection_item.id).all()
        image_results = []

        for image_item in image_items:
            assessment = s.query(DamageAssessment).filter_by(image_id=image_item.id).first()
            detections = s.query(DamageDetection).filter_by(image_id=image_item.id).all()

            image_results.append({
                "image_id": image_item.id,
                "quality": image_item.quality,
                "message": image_item.message,
                "assessment": ({
                    "priority": assessment.priority,
                    "status": assessment.status,
                    "reason": assessment.reason,
                    "detection_count": assessment.detection_count,
                    "average_confidence": assessment.average_confidence,
                    "manual_review": bool(assessment.manual_review)
                } if assessment else None),
                "detections": [
                    {
                        "class_name": d.class_name,
                        "confidence": d.confidence,
                        "bounding_box": [d.x1, d.y1, d.x2, d.y2]
                    }
                    for d in detections
                ]
            })

        output.append({
            "inspection_id": inspection_item.inspection_id,
            "inspection_date": inspection_item.inspection_date.isoformat() if inspection_item.inspection_date else None,
            "status": inspection_item.status,
            "notes": inspection_item.notes,
            "images": image_results
        })

    return {
        "asset_id": asset.id,
        "asset_name": asset.name,
        "inspections": output
    }


@router.get("/maintenance/queue")
def maintenance_queue(s: Session = Depends(db), u=Depends(current)):
    """Preliminary maintenance triage; not a structural safety certification."""
    assets = s.query(Asset).all()
    queue = []

    for asset in assets:
        latest = (
            s.query(Inspection)
            .filter_by(asset_id=asset.id, inspector_id=u.id)
            .order_by(Inspection.inspection_date.desc())
            .first()
        )

        if not latest:
            queue.append({
                "asset_id": asset.id,
                "infrastructure_id": asset.infrastructure_id,
                "asset_name": asset.name,
                "location": asset.location,
                "priority": "MANUAL_REVIEW",
                "status": "NO_INSPECTION",
                "recommended_action": "Schedule an initial infrastructure inspection.",
                "reason": "No inspection record is available for this user.",
                "inspection_id": None,
                "inspection_date": None,
                "image_count": 0,
                "assessed_image_count": 0,
                "detection_count": 0,
                "manual_review": True
            })
            continue

        images = s.query(Image).filter_by(inspection_id=latest.id).all()
        image_ids = [item.id for item in images]
        assessments = (
            s.query(DamageAssessment)
            .filter(DamageAssessment.image_id.in_(image_ids))
            .all()
            if image_ids else []
        )

        priorities = {item.priority for item in assessments}
        needs_review = (
            not assessments
            or len(assessments) < len(images)
            or any(
                item.manual_review
                or item.priority == "INCONCLUSIVE"
                or item.status == "NO_DETECTIONS"
                for item in assessments
            )
            or not priorities.issubset({"HIGH", "MEDIUM", "LOW"})
        )

        if needs_review:
            priority = "MANUAL_REVIEW"
            action = "Arrange manual inspection and verify image quality and AI findings."
            reason = "Latest inspection has missing, inconclusive, or manually flagged results."
        elif "HIGH" in priorities:
            priority = "HIGH"
            action = "Arrange an urgent engineering review to determine maintenance requirements."
            reason = "At least one latest-inspection assessment has HIGH preliminary priority."
        elif "MEDIUM" in priorities:
            priority = "MEDIUM"
            action = "Schedule a detailed inspection and maintenance review."
            reason = "At least one latest-inspection assessment has MEDIUM preliminary priority."
        else:
            priority = "LOW"
            action = "Continue routine monitoring and the planned inspection schedule."
            reason = "Available latest-inspection assessments have LOW preliminary priority."

        queue.append({
            "asset_id": asset.id,
            "infrastructure_id": asset.infrastructure_id,
            "asset_name": asset.name,
            "location": asset.location,
            "priority": priority,
            "status": latest.status,
            "recommended_action": action,
            "reason": reason,
            "inspection_id": latest.inspection_id,
            "inspection_date": latest.inspection_date.isoformat() if latest.inspection_date else None,
            "image_count": len(images),
            "assessed_image_count": len(assessments),
            "detection_count": sum(item.detection_count or 0 for item in assessments),
            "manual_review": priority == "MANUAL_REVIEW"
        })

    order = {"HIGH": 0, "MANUAL_REVIEW": 1, "MEDIUM": 2, "LOW": 3}
    queue.sort(key=lambda item: order.get(item["priority"], 4))

    return {
        "total_assets": len(queue),
        "high_priority": sum(item["priority"] == "HIGH" for item in queue),
        "manual_review": sum(item["priority"] == "MANUAL_REVIEW" for item in queue),
        "medium_priority": sum(item["priority"] == "MEDIUM" for item in queue),
        "low_priority": sum(item["priority"] == "LOW" for item in queue),
        "items": queue
    }

@router.get("/analytics/summary")
def analytics_summary(s: Session = Depends(db), u=Depends(current)):
    inspections = (
        s.query(Inspection)
        .filter_by(inspector_id=u.id)
        .all()
    )
    inspection_ids = [item.id for item in inspections]

    images = (
        s.query(Image)
        .filter(Image.inspection_id.in_(inspection_ids))
        .all()
        if inspection_ids else []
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
        .all()
        if image_ids else []
    )

    priority_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "INCONCLUSIVE": 0}
    for item in assessments:
        priority_counts[item.priority] = priority_counts.get(item.priority, 0) + 1

    class_counts = {}
    for item in detections:
        class_counts[item.class_name] = class_counts.get(item.class_name, 0) + 1

    return {
        "asset_count": s.query(Asset).count(),
        "inspection_count": len(inspections),
        "image_count": len(images),
        "analysed_image_count": len(assessments),
        "detection_count": len(detections),
        "priority_counts": priority_counts,
        "damage_class_counts": class_counts,
        "manual_review_count": sum(1 for item in assessments if item.manual_review)
    }






@router.get("/analytics/global-summary")
def global_analytics_summary(
    s: Session = Depends(db),
    u=Depends(require_roles("CIVIL_ENGINEER", "INFRA_MANAGER", "MAINTENANCE_ENGINEER", "ADMIN"))
):
    inspections = s.query(Inspection).all()
    inspection_ids = [item.id for item in inspections]

    images = (
        s.query(Image)
        .filter(Image.inspection_id.in_(inspection_ids))
        .all()
        if inspection_ids else []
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
        .all()
        if image_ids else []
    )

    priority_counts = {
        "HIGH": 0,
        "MEDIUM": 0,
        "LOW": 0,
        "INCONCLUSIVE": 0
    }

    for item in assessments:
        priority = (item.priority or "INCONCLUSIVE").upper()
        priority_counts[priority] = priority_counts.get(priority, 0) + 1

    class_counts = {}
    for item in detections:
        class_name = item.class_name or "UNKNOWN"
        class_counts[class_name] = class_counts.get(class_name, 0) + 1

    return {
        "scope": "GLOBAL",
        "asset_count": s.query(Asset).count(),
        "inspection_count": len(inspections),
        "image_count": len(images),
        "analysed_image_count": len(assessments),
        "detection_count": len(detections),
        "priority_counts": priority_counts,
        "damage_class_counts": class_counts,
        "manual_review_count": sum(
            1 for item in assessments if item.manual_review
        )
    }

@router.get("/maintenance/global-queue")
def global_maintenance_queue(
    s: Session = Depends(db),
    u=Depends(require_roles("CIVIL_ENGINEER", "INFRA_MANAGER", "MAINTENANCE_ENGINEER", "ADMIN"))
):
    """Global preliminary AI-assisted triage, not verified maintenance progress or structural certification."""
    assets = s.query(Asset).all()
    queue = []

    for asset in assets:
        latest = (
            s.query(Inspection)
            .filter_by(asset_id=asset.id)
            .order_by(Inspection.inspection_date.desc())
            .first()
        )

        if not latest:
            queue.append({
                "asset_id": asset.id,
                "infrastructure_id": asset.infrastructure_id,
                "asset_name": asset.name,
                "location": asset.location,
                "priority": "MANUAL_REVIEW",
                "status": "NO_INSPECTION",
                "recommended_action": "Schedule an initial infrastructure inspection.",
                "reason": "No inspection record exists for this asset.",
                "inspection_id": None,
                "inspection_date": None,
                "image_count": 0,
                "assessed_image_count": 0,
                "detection_count": 0,
                "manual_review": True
            })
            continue

        images = s.query(Image).filter_by(inspection_id=latest.id).all()
        image_ids = [item.id for item in images]

        assessments = (
            s.query(DamageAssessment)
            .filter(DamageAssessment.image_id.in_(image_ids))
            .all()
            if image_ids else []
        )

        priorities = {(item.priority or "").upper() for item in assessments}

        needs_review = (
            not assessments
            or len(assessments) < len(images)
            or any(
                item.manual_review
                or (item.priority or "").upper() == "INCONCLUSIVE"
                or item.status == "NO_DETECTIONS"
                for item in assessments
            )
            or not priorities.issubset({"HIGH", "MEDIUM", "LOW"})
        )

        if needs_review:
            priority = "MANUAL_REVIEW"
            action = "Arrange manual inspection and verify image quality and AI findings."
            reason = "Latest inspection has missing, inconclusive, or manually flagged results."
        elif "HIGH" in priorities:
            priority = "HIGH"
            action = "Arrange an urgent engineering review to determine maintenance requirements."
            reason = "At least one latest-inspection assessment has HIGH preliminary priority."
        elif "MEDIUM" in priorities:
            priority = "MEDIUM"
            action = "Schedule a detailed inspection and maintenance review."
            reason = "At least one latest-inspection assessment has MEDIUM preliminary priority."
        else:
            priority = "LOW"
            action = "Continue routine monitoring and the planned inspection schedule."
            reason = "Available latest-inspection assessments have LOW preliminary priority."

        queue.append({
            "asset_id": asset.id,
            "infrastructure_id": asset.infrastructure_id,
            "asset_name": asset.name,
            "location": asset.location,
            "priority": priority,
            "status": latest.status,
            "recommended_action": action,
            "reason": reason,
            "inspection_id": latest.inspection_id,
            "inspection_date": latest.inspection_date.isoformat() if latest.inspection_date else None,
            "image_count": len(images),
            "assessed_image_count": len(assessments),
            "detection_count": sum(item.detection_count or 0 for item in assessments),
            "manual_review": priority == "MANUAL_REVIEW"
        })

    order = {"HIGH": 0, "MANUAL_REVIEW": 1, "MEDIUM": 2, "LOW": 3}
    queue.sort(key=lambda item: order.get(item["priority"], 4))

    return {
        "scope": "GLOBAL",
        "basis": "LATEST_INSPECTION_PER_ASSET",
        "total_assets": len(queue),
        "high_priority": sum(item["priority"] == "HIGH" for item in queue),
        "manual_review": sum(item["priority"] == "MANUAL_REVIEW" for item in queue),
        "medium_priority": sum(item["priority"] == "MEDIUM" for item in queue),
        "low_priority": sum(item["priority"] == "LOW" for item in queue),
        "items": queue
    }

# ---------------- ADMIN USER MANAGEMENT AND AUDIT ----------------

@router.get("/admin/users")
def admin_list_users(
    limit: int = 100,
    offset: int = 0,
    s: Session = Depends(db),
    u=Depends(require_roles("ADMIN"))
):
    limit = max(1, min(limit, 200))
    offset = max(0, offset)

    users = (
        s.query(User)
        .order_by(User.id.asc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return {
        "total": s.query(User).count(),
        "users": [
            {
                "id": item.id,
                "name": item.name,
                "email": item.email,
                "role": item.role,
                "created": item.created.isoformat() if item.created else None
            }
            for item in users
        ]
    }


@router.patch("/admin/users/{user_id}/role")
def admin_update_user_role(
    user_id: int,
    payload: UserRoleUpdate,
    s: Session = Depends(db),
    u=Depends(require_roles("ADMIN"))
):
    allowed_roles = {
        "INFRA_INSPECTOR",
        "CIVIL_ENGINEER",
        "INFRA_MANAGER",
        "MAINTENANCE_ENGINEER",
        "ADMIN"
    }

    new_role = payload.role.strip().upper()

    if new_role not in allowed_roles:
        raise HTTPException(400, "Invalid role.")

    target = s.get(User, user_id)

    if not target:
        raise HTTPException(404, "User not found.")

    previous_role = (target.role or "").upper()

    if target.id == u.id and new_role != "ADMIN":
        raise HTTPException(400, "You cannot remove your own Admin access.")

    if previous_role == new_role:
        return {
            "message": "User already has this role.",
            "user_id": target.id,
            "role": target.role
        }

    if previous_role == "ADMIN" and new_role != "ADMIN":
        admin_count = s.query(User).filter(User.role == "ADMIN").count()
        if admin_count <= 1:
            raise HTTPException(400, "Cannot remove the last remaining Admin.")

    target.role = new_role

    audit = AuditLog(
        actor_user_id=u.id,
        target_user_id=target.id,
        action="USER_ROLE_CHANGED",
        previous_role=previous_role,
        new_role=new_role,
        details="User role updated by an Admin."
    )

    s.add(audit)
    s.commit()
    s.refresh(target)

    return {
        "message": "User role updated successfully.",
        "user_id": target.id,
        "previous_role": previous_role,
        "new_role": target.role
    }


@router.get("/admin/audit-logs")
def admin_get_audit_logs(
    limit: int = 100,
    offset: int = 0,
    s: Session = Depends(db),
    u=Depends(require_roles("ADMIN"))
):
    limit = max(1, min(limit, 200))
    offset = max(0, offset)

    logs = (
        s.query(AuditLog)
        .order_by(AuditLog.created.desc(), AuditLog.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return {
        "total": s.query(AuditLog).count(),
        "logs": [
            {
                "id": item.id,
                "actor_user_id": item.actor_user_id,
                "target_user_id": item.target_user_id,
                "action": item.action,
                "previous_role": item.previous_role,
                "new_role": item.new_role,
                "details": item.details,
                "created": item.created.isoformat() if item.created else None
            }
            for item in logs
        ]
    }
