"""Independent BAC Analysis routes (preserves bse_scans/ and Apify integration)."""

from fastapi import APIRouter, Depends, HTTPException, status

from stock_intel.api.dependencies import verify_auth
from stock_intel.bac.service import (
    BACReportDetail,
    BACReportSummary,
    BACRunRequest,
    BACService,
    BACServiceError,
)
from stock_intel.config import Settings, get_settings

router = APIRouter(prefix="/api/bac", tags=["bac-analysis"], dependencies=[Depends(verify_auth)])


@router.get("/reports", response_model=list[BACReportSummary])
def list_bac_reports(settings: Settings = Depends(get_settings)) -> list[BACReportSummary]:
    return BACService(settings=settings).list_reports()


@router.get("/reports/{report_id}", response_model=BACReportDetail)
def get_bac_report(report_id: str, settings: Settings = Depends(get_settings)) -> BACReportDetail:
    try:
        return BACService(settings=settings).get_report(report_id)
    except BACServiceError as exc:
        raise HTTPException(status_code=exc.status_code or status.HTTP_404_NOT_FOUND, detail=exc.message) from exc


@router.post("/run", response_model=BACReportDetail)
def run_bac_scan(req: BACRunRequest, settings: Settings = Depends(get_settings)) -> BACReportDetail:
    try:
        return BACService(settings=settings).run_apify_scan(req)
    except BACServiceError as exc:
        code = exc.status_code if exc.status_code in (400, 401, 403, 404, 429) else status.HTTP_502_BAD_GATEWAY
        raise HTTPException(status_code=code, detail=exc.message) from exc
