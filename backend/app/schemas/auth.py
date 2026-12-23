"""登录与注册接口的请求和响应模型。"""

from pydantic import BaseModel, Field

from app.schemas.user import (
    PASSWORD_MAX_LENGTH,
    PASSWORD_MIN_LENGTH,
    UserResponse,
)


class LoginRequest(BaseModel):
    """账号密码登录请求体（不限旧密码长度，兼容历史演示账号）。"""

    username: str = Field(min_length=1, max_length=50)  # 登录账号
    password: str = Field(min_length=1)  # 用户输入的登录密码


class LoginResponse(BaseModel):
    """登录成功返回访问令牌与当前用户信息。"""

    token: str  # 登录成功后用于请求认证的令牌
    user: UserResponse  # 登录用户的公开资料


class RegisterRequest(BaseModel):
    """新用户注册请求体（与前端注册页保持 6～64 位密码长度一致）。"""

    username: str = Field(min_length=1, max_length=50)  # 登录账号
    # 注册密码须满足新账号的长度要求，登录仍兼容旧密码。
    password: str = Field(
        min_length=PASSWORD_MIN_LENGTH,
        max_length=PASSWORD_MAX_LENGTH,
    )
    name: str | None = Field(default=None, max_length=50)  # 用户显示名称
