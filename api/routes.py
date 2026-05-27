"""
api/routes.py
REST API 路由 —— 支持普通请求 + 流式 SSE。
"""
from __future__ import annotations

from typing import Optional, Literal
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import json

from services.agent_service import get_agent_service

router = APIRouter(prefix="/api/v1/agent", tags=["Multi-Agent"])


# ── 请求 / 响应模型 ──────────────────────────────────────────────────────────
class RunRequest(BaseModel):
    user_input: str
    thread_id: Optional[str] = None
    uploaded_files: list[dict] = []
    stream: bool = False  # 是否使用 SSE 流式返回


class ResumeRequest(BaseModel):
    thread_id: str
    human_feedback: str


# ── 接口 1：发起任务 ─────────────────────────────────────────────────────────
@router.post("/run")
async def run_agent(request: RunRequest):
    """
    前端问答框发送消息的入口。
    Supervisor 自动规划并执行，无需前端指定调用哪个 agent。
    设置 stream=true 使用 SSE 流式返回中间状态。
    """
    service = get_agent_service()

    if request.stream:
        return StreamingResponse(
            _stream_wrapper(service, request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        result = await service.run(
            user_input=request.user_input,
            uploaded_files=request.uploaded_files,
            thread_id=request.thread_id,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def _stream_wrapper(service, request: RunRequest):
    """将 AsyncGenerator 包装为 SSE 格式"""
    async for event in service.run_stream(
        user_input=request.user_input,
        uploaded_files=request.uploaded_files,
        thread_id=request.thread_id,
    ):
        # 使用 default=str 以防止遇到不可序列化的自定义对象
        yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


# ── 接口 2：直接流式接口 ────────────────────────────────────────────────────
@router.post("/stream")
async def run_agent_stream(request: RunRequest):
    """SSE 流式接口（简化版，等同于 /run?stream=true）"""
    service = get_agent_service()
    return StreamingResponse(
        _stream_wrapper(service, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


# ── 接口 3：带文件上传 ──────────────────────────────────────────────────────
@router.post("/run-with-files")
async def run_agent_with_files(
    user_input: str = Form(...),
    thread_id: Optional[str] = Form(None),
    files: list[UploadFile] = File(default=[]),
):
    """支持直接上传文件的接口（multipart/form-data）"""
    service = get_agent_service()

    uploaded = []
    for f in files:
        content = await f.read()
        uploaded.append({
            "file_id": f.filename,
            "filename": f.filename,
            "content_type": f.content_type or "application/octet-stream",
            "parsed_text": content.decode("utf-8", errors="ignore"),
        })

    try:
        result = await service.run(
            user_input=user_input,
            uploaded_files=uploaded,
            thread_id=thread_id,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── 接口 4：人工审核后恢复 ──────────────────────────────────────────────────
@router.post("/resume")
async def resume_agent(request: ResumeRequest):
    """
    当状态为 'interrupted' 时，前端展示审核界面，
    用户提交意见后调用此接口恢复图执行。
    """
    service = get_agent_service()
    try:
        result = await service.resume(
            thread_id=request.thread_id,
            human_feedback=request.human_feedback,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── 接口 5：查询会话状态 ────────────────────────────────────────────────────
@router.get("/state/{thread_id}")
async def get_agent_state(thread_id: str):
    """轮询当前任务进度，前端可用于进度条展示"""
    service = get_agent_service()
    return await service.get_state(thread_id)


# ── 接口 6：提交用户反馈 ────────────────────────────────────────────────────
class FeedbackRequest(BaseModel):
    thread_id: str
    rating: Literal["up", "down"]
    comment: str = ""


@router.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    """用户对结果进行点赞/点踩"""
    from feedback.collector import FeedbackCollector
    collector = FeedbackCollector()
    collector.record(
        thread_id=request.thread_id,
        user_id=None,
        rating=request.rating,
        comment=request.comment,
    )
    return {"status": "ok"}
