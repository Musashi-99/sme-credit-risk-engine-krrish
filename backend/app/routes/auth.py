"""
Authentication API — JWT-based login/register.
"""

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
import jwt
from datetime import datetime, timedelta
import bcrypt

router = APIRouter(prefix="/api/auth", tags=["auth"])

SECRET_KEY = "sme-credit-risk-secret-key-change-in-production"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_HOURS = 24

def hash_password(password: str) -> str:
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode('utf-8'), salt).decode('utf-8')

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))

# In-memory user store
_users_db = {
    "admin@creditrisk.com": {
        "email": "admin@creditrisk.com",
        "name": "Admin User",
        "role": "admin",
        "hashed_password": hash_password("admin123"),
    },
    "analyst@creditrisk.com": {
        "email": "analyst@creditrisk.com",
        "name": "Credit Analyst",
        "role": "analyst",
        "hashed_password": hash_password("analyst123"),
    },
}


class LoginRequest(BaseModel):
    email: str
    password: str


class RegisterRequest(BaseModel):
    email: str
    password: str
    name: str
    role: str = "analyst"


class TokenResponse(BaseModel):
    access_token: str
    token_type: str
    user: dict


def create_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


@router.post("/login", response_model=TokenResponse)
async def login(request: LoginRequest):
    """Login and get JWT token."""
    user = _users_db.get(request.email)
    if not user or not verify_password(request.password, user["hashed_password"]):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_token({"sub": user["email"], "role": user["role"]})
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "email": user["email"],
            "name": user["name"],
            "role": user["role"],
        },
    }


@router.post("/register", response_model=TokenResponse)
async def register(request: RegisterRequest):
    """Register a new user."""
    if request.email in _users_db:
        raise HTTPException(status_code=400, detail="Email already registered")

    hashed = hash_password(request.password)
    _users_db[request.email] = {
        "email": request.email,
        "name": request.name,
        "role": request.role,
        "hashed_password": hashed,
    }

    token = create_token({"sub": request.email, "role": request.role})
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "email": request.email,
            "name": request.name,
            "role": request.role,
        },
    }
