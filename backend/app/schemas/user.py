"""用户管理与修改密码相关的请求和响应模型。"""

from pydantic import BaseModel, ConfigDict, Field

# 注册、管理员新增和本人改密共用同一套新密码长度边界；登录与原密码验证保留兼容旧账号。
PASSWORD_MIN_LENGTH = 6
PASSWORD_MAX_LENGTH = 64


class UserResponse(BaseModel):
    """对外返回的用户信息（不含密码字段）。"""

    id: int  # 用户 ID
    username: str  # 登录账号
    name: str  # 用户显示名称
    role: str  # 账号角色，区分管理员与普通用户
    email: str | None = None  # 联系邮箱
    phone: str | None = None  # 联系电话
    avatar: str | None = None  # 用户头像路径
    status: int  # 账号状态，1 为正常，0 为禁用

    model_config = ConfigDict(from_attributes=True)


class UserCreateRequest(BaseModel):
    """管理员新增用户请求参数。"""

    username: str = Field(min_length=1, max_length=50, description="登录账号")
    password: str = Field(
        default="123456",
        min_length=PASSWORD_MIN_LENGTH,
        max_length=PASSWORD_MAX_LENGTH,
        description="初始密码（6～64 位）",
    )
    name: str | None = Field(default=None, max_length=50, description="显示名称")
    email: str | None = Field(default=None, max_length=50, description="邮箱")
    phone: str | None = Field(default=None, max_length=50, description="手机号")
    avatar: str | None = Field(default=None, max_length=50, description="头像路径")
    role: str = Field(default="user", description="角色：user 或 admin")
    status: int = Field(default=1, description="状态：1正常 0禁用")


class UserUpdateRequest(BaseModel):
    """更新个人资料或管理员编辑用户的请求参数。"""

    name: str | None = Field(default=None, max_length=50)  # 用户显示名称
    email: str | None = Field(default=None, max_length=50)  # 联系邮箱
    phone: str | None = Field(default=None, max_length=50)  # 联系电话
    avatar: str | None = Field(default=None, max_length=50)  # 用户头像路径
    role: str | None = None  # 账号角色，区分管理员与普通用户
    status: int | None = None  # 账号状态，1 为正常，0 为禁用


class PasswordUpdateRequest(BaseModel):
    """修改当前登录用户密码的请求参数。"""

    old_password: str = Field(min_length=1, description="原密码")
    new_password: str = Field(
        min_length=PASSWORD_MIN_LENGTH,
        max_length=PASSWORD_MAX_LENGTH,
        description="新密码（6～64 位）",
    )
