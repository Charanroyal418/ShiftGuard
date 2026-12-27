# ShiftGuard API Documentation (Phase 1)

Base URL (local development): `http://127.0.0.1:8000`

Interactive OpenAPI / Swagger UI is served automatically at `/docs` when running FastAPI.

## Endpoints (Phase 1 Foundation)

### `GET /health`
Returns service liveness, version, and UTC timestamp.

### `GET /api/v1/system/status`
Returns non-diagnostic research disclaimer, active database scheme, and per-phase module readiness (`ready`, `pending`, or `disabled_no_paired_data`).

### `GET /api/v1/models/active`
Returns HTTP `503` (`model_not_trained`) until Phase 3 registers and persists a trained ML artifact.

## Error Format
All errors return structured JSON:
```json
{
  "error": {
    "code": "model_not_trained",
    "message": "No trained ML model artifact is registered yet (scheduled for Phase 3)."
  }
}
```
