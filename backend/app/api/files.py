"""站内文件上传接口：校验后缀白名单，分块写入时核对累计字节数。"""

import os
import time
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile

from app.common.exceptions import BusinessException
from app.common.response import Response
from app.config import ALLOWED_EXTENSIONS, MAX_FILE_SIZE, UPLOAD_DIR
from app.dependencies.auth import get_current_user
from app.models.user import User
from app.multimodal.image_caption import detect_image_mime
from app.schemas.file import FileResponse

router = APIRouter(prefix="/files", tags=["文件管理"])

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}


def _write_upload(file: UploadFile, save_path: Path, check_image: bool) -> int:
    """分块写入并检查真实大小；首段不足 12 字节时继续收集图片文件头。"""
    written = 0
    head = bytearray()
    with open(save_path, "wb") as target:
        while chunk := file.file.read(1024 * 1024):
            if check_image:
                head.extend(chunk[: 12 - len(head)])
                if len(head) == 12:
                    _check_image_header(head)
                    check_image = False

            # 先核对累计字节数，再决定是否允许这一块落盘。
            written += len(chunk)
            if written > MAX_FILE_SIZE:
                raise BusinessException(message=f"文件不能超过 {MAX_FILE_SIZE // 1024 // 1024}MB", code=400)
            target.write(chunk)

    # 空文件与不足 12 字节的短图片分别处理。
    if written == 0:
        raise BusinessException(message="上传文件不能为空", code=400)
    if check_image:
        _check_image_header(head)
    return written


def _check_image_header(head: bytearray) -> None:
    """按文件签名识别图片，不依赖上传者声明的类型。"""
    if detect_image_mime(bytes(head)) is None:
        raise BusinessException(message="上传文件不是有效的图片内容", code=400)


@router.post(
    "/upload",
    summary="上传文件到站内目录",
    description="需要登录。校验后缀白名单，写入时按累计字节数检查上限，超限即清理文件。",
)
def upload(
    _user: Annotated[User, Depends(get_current_user)],
    file: UploadFile = File(...),
):
    """将合法文件流式写入 UPLOAD_DIR 并返回站内访问地址。"""
    if not file.filename:
        raise BusinessException(message="文件名不能为空", code=400)

    original_name = os.path.basename(file.filename)
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise BusinessException(message=f"不支持的文件后缀：{ext}", code=400)

    # 先用表单解析器统计的大小快速拦截超限文件，写入时再独立计数。
    if file.size is not None and file.size > MAX_FILE_SIZE:
        raise BusinessException(
            message=f"文件不能超过 {MAX_FILE_SIZE // 1024 // 1024}MB", code=400
        )

    disk_name = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}{ext}"
    save_path = UPLOAD_DIR / disk_name

    try:
        written = _write_upload(file, save_path, ext in IMAGE_EXTENSIONS)
    except Exception:
        # 校验或写入失败时文件已关闭，Windows 下也可以清除不完整文件。
        save_path.unlink(missing_ok=True)
        raise

    return Response.success(
        data=FileResponse(
            original_name=original_name,
            disk_name=disk_name,
            size=written,
            url=f"/uploads/{disk_name}",
        )
    )
