import uvicorn
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.responses import RedirectResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from sqlalchemy import create_engine, Column, Integer, String, ForeignKey, text
from sqlalchemy.orm import sessionmaker, Session, declarative_base, relationship
from pydantic import BaseModel
from passlib.context import CryptContext
from jose import JWTError, jwt
from datetime import datetime, timedelta
from deep_translator import GoogleTranslator
from typing import List, Optional
import os

# --- YAPAY ZEKA KÜTÜPHANESİ ---
from transformers import pipeline

# --- AYARLAR ---
SECRET_KEY = "bu_cok_gizli_bir_anahtardir_degistirmeyi_unutmayin"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30
SQLALCHEMY_DATABASE_URL = "sqlite:///./son_ceviri_projesi.db"

# --- YAPAY ZEKA MODELİ (PyTorch) ---
print("--- SISTEM BASLATILIYOR ---")
pipeline_model = None
try:
    print("Yapay zeka modeli yukleniyor (Bu islem biraz zaman alabilir)...")
    # Python 3.9 ve Windows uyumlulugu icin framework='pt'
    pipeline_model = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        framework="pt"
    )
    print("Yapay Zeka Modeli Hazir!")
except Exception as e:
    print(f"Model yuklenemedi (Sadece ceviri calisacak): {e}")

# --- VERITABANI ---
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    translations = relationship("Translation", back_populates="owner")

class Translation(Base):
    __tablename__ = "translations"
    id = Column(Integer, primary_key=True, index=True)
    source_text = Column(String)
    translated_text = Column(String)
    source_lang = Column(String)
    target_lang = Column(String)
    sentiment_label = Column(String, default="N/A")
    sentiment_score = Column(String, default="0.0")
    user_id = Column(Integer, ForeignKey("users.id"))
    owner = relationship("User", back_populates="translations")

Base.metadata.create_all(bind=engine)

# --- PYDANTIC SEMALARI (v1 Uyumlu) ---
class TranslationCreate(BaseModel):
    text: str
    source_lang: str = "auto"
    target_lang: str = "tr"

class TranslationResponse(BaseModel):
    id: int
    source_text: str
    translated_text: str
    source_lang: str
    target_lang: str
    sentiment_label: Optional[str] = None
    sentiment_score: Optional[str] = None

    class Config:
        # Pydantic v1 için 'orm_mode' zorunludur. 
        # Yeni versiyonlardaki 'from_attributes' Python 3.9'da hata verir.
        orm_mode = True

class UserCreate(BaseModel):
    username: str
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str

# --- GUVENLIK ---
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

def get_password_hash(password):
    return pwd_context.hash(password)

def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Kimlik dogrulanamadi",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    user = db.query(User).filter(User.username == username).first()
    if user is None:
        raise credentials_exception
    return user

# --- UYGULAMA ---
app = FastAPI(title="Proje Final Surumu", description="Stabil Versiyon")

# Anasayfa Yonlendirmesi
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

@app.get("/health", tags=["Sistem"])
def health_check(db: Session = Depends(get_db)):
    ai_status = "Aktif" if pipeline_model else "Pasif"
    try:
        db.execute(text("SELECT 1"))
        return {"durum": "Calisiyor", "veritabani": "Bagli", "yapay_zeka": ai_status}
    except Exception as e:
        return {"durum": "Hata", "detay": str(e)}

@app.post("/register", tags=["Yetkilendirme"])
def register(user: UserCreate, db: Session = Depends(get_db)):
    if db.query(User).filter(User.username == user.username).first():
        raise HTTPException(status_code=400, detail="Kullanici adi zaten alinmis")
    new_user = User(username=user.username, hashed_password=get_password_hash(user.password))
    db.add(new_user)
    db.commit()
    return {"mesaj": "Kayit basarili"}

@app.post("/token", response_model=Token, tags=["Yetkilendirme"])
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == form_data.username).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Hatali kullanici adi veya sifre")
    access_token = create_access_token(data={"sub": user.username})
    return {"access_token": access_token, "token_type": "bearer"}

@app.post("/translate", response_model=TranslationResponse, tags=["Islemler"])
def create_translation(request: TranslationCreate, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    try:
        # 1. Ceviri
        translator = GoogleTranslator(source=request.source_lang, target=request.target_lang)
        translated = translator.translate(request.text)

        # 2. AI Analiz
        label = "N/A"
        score = "0.0"
        if pipeline_model:
            # Metni kisalt (Model limiti)
            analyze_text = request.text[:512]
            if analyze_text.strip():
                result = pipeline_model(analyze_text)[0]
                label = result['label']
                score = str(round(result['score'], 4))

        # 3. Kayit
        new_entry = Translation(
            source_text=request.text,
            translated_text=translated,
            source_lang=request.source_lang,
            target_lang=request.target_lang,
            sentiment_label=label,
            sentiment_score=score,
            user_id=current_user.id
        )
        db.add(new_entry)
        db.commit()
        db.refresh(new_entry)
        return new_entry
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Islem hatasi: {str(e)}")

@app.get("/translations", response_model=List[TranslationResponse], tags=["Islemler"])
def get_translations(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    return db.query(Translation).filter(Translation.user_id == current_user.id).all()

@app.delete("/translations/{t_id}", tags=["Islemler"])
def delete_translation(t_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    item = db.query(Translation).filter(Translation.id == t_id, Translation.user_id == current_user.id).first()
    if not item:
        raise HTTPException(status_code=404, detail="Kayit bulunamadi")
    db.delete(item)
    db.commit()
    return {"mesaj": "Silindi"}

if __name__ == "__main__":
    # Port 8000'de baslat
    uvicorn.run(app, host="127.0.0.1", port=8000)
