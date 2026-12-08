# InfraScan – AI-Powered Crack & Damage Assessment

## Overview
InfraScan is an AI-assisted civil infrastructure inspection platform for recording assets, uploading inspection images, analyzing visible surface damage, reviewing findings, and generating reports.

## Supported Infrastructure
- Roads and highways
- Bridges
- Buildings
- Concrete surfaces

## Features
- JWT authentication and role-based access
- Asset registration and inspection management
- Image upload and preprocessing
- Image quality assessment
- YOLO-based damage detection
- U-Net-based crack-like segmentation
- LOW, MEDIUM, HIGH and INCONCLUSIVE priorities
- EigenCAM explainability
- Dashboard analytics
- In-app alerts and maintenance queue
- Asset map and inspection history
- PDF, CSV and XLSX report exports

## Technology Stack
- Frontend: React and Vite
- Backend: Python and FastAPI
- Database: PostgreSQL 16
- Image processing: OpenCV
- Detection: YOLO
- Segmentation: U-Net
- Explainability: EigenCAM
- Deployment: Docker Compose

## Verified Model Artifacts
- backend/models/rdd2022_best.pt
- backend/models/cfd_unet_split42_best.pth

## Datasets
- SDNET2018
- RDD2022
- CFD

## Running the Application
From the project root, run:

    docker compose -f docker-compose.yml -f docker-compose.m4.yml up -d

Check containers:

    docker compose -f docker-compose.yml -f docker-compose.m4.yml ps

## Application URLs
- Frontend: http://localhost:5174
- Backend API: http://localhost:8001/api
- API documentation: http://localhost:8001/docs
- Health endpoint: http://localhost:8001/api/health

## Main API Endpoints
- POST /api/auth/register
- POST /api/auth/login
- GET /api/auth/me
- POST /api/assets
- GET /api/assets
- POST /api/inspections
- GET /api/inspections
- POST /api/images/inspection/{inspection_id}/upload
- GET /api/assets/map
- GET /api/assets/{asset_id}/history
- GET /api/maintenance/queue
- GET /api/analytics/summary
- GET /api/reports/inspections/{inspection_id}/export

## Report Formats
PDF, CSV and XLSX.

## Important Limitations
- AI output is preliminary inspection assistance, not structural safety certification.
- Human review is required for uncertain or inconclusive results.
- Physical crack measurements require image calibration.
- Alerts are currently in-app; external email, SMS and push delivery are not verified.
- Map accuracy depends on valid asset coordinates.
- Current deployment is local Docker, not public production.

## Project Status
M4 completion is subject to final application, API, database, export and regression verification.
