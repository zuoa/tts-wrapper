from __future__ import annotations

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.auth import verify_api_key
from app.config import HF_MIRRORS
from app.schemas import (
    DownloadTaskInfo,
    ModelDownloadRequest,
    ModelListResponse,
    ModelLoadRequest,
)

router = APIRouter(prefix="/v1/models", tags=["Models"], dependencies=[Depends(verify_api_key)])


@router.get("", response_model=ModelListResponse)
async def list_models(request: Request) -> ModelListResponse:
    settings = request.app.state.settings
    model_manager = request.app.state.model_manager
    engine = request.app.state.engine
    return ModelListResponse(
        data=model_manager.list_models(),
        active_model=engine.active_model_id,
        default_model=settings.tts_default_model,
        hf_endpoint=model_manager.hf_endpoint,
        mirrors=HF_MIRRORS,
    )


@router.post("/download", response_model=DownloadTaskInfo, status_code=status.HTTP_202_ACCEPTED)
async def download_model(body: ModelDownloadRequest, request: Request) -> DownloadTaskInfo:
    model_manager = request.app.state.model_manager
    try:
        return model_manager.start_download(
            repo_id=body.repo_id,
            source=body.source,
            custom_endpoint=body.endpoint,
            hf_token=body.hf_token,
            auto_load=body.auto_load,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": {"message": str(exc), "type": "invalid_request_error", "code": "invalid_endpoint"}},
        ) from exc


@router.get("/downloads", response_model=list[DownloadTaskInfo])
async def list_downloads(request: Request) -> list[DownloadTaskInfo]:
    model_manager = request.app.state.model_manager
    return model_manager.list_tasks()


@router.get("/downloads/{task_id}", response_model=DownloadTaskInfo)
async def get_download_status(task_id: str, request: Request) -> DownloadTaskInfo:
    model_manager = request.app.state.model_manager
    task = model_manager.get_task(task_id)
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": {"message": f"Download task '{task_id}' not found.", "type": "not_found_error"}},
        )
    return task


@router.post("/load")
async def load_model(body: ModelLoadRequest, request: Request) -> dict[str, str]:
    model_manager = request.app.state.model_manager
    try:
        local_path = await anyio.to_thread.run_sync(model_manager.load_model, body.repo_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": {"message": str(exc), "type": "not_found_error", "code": "model_not_downloaded"}},
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": {"message": f"Failed to load model: {exc}", "type": "server_error"}},
        ) from exc
    return {
        "status": "loaded",
        "model": body.repo_id,
        "local_path": str(local_path),
    }


@router.post("/unload")
async def unload_model(request: Request) -> dict[str, str]:
    engine = request.app.state.engine
    await anyio.to_thread.run_sync(engine.unload_model)
    return {"status": "unloaded"}
