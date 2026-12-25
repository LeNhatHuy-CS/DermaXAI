import os
from pathlib import Path
import uuid
import pytest
from fastapi.testclient import TestClient

@pytest.fixture(scope="session", autouse=True)
def configure(tmp_path_factory):
    root = tmp_path_factory.mktemp("dermax-tests")
    os.environ.update(STORAGE_DIR=str(root), AI_FAKE="true", DEMO_MODE="true", JWT_SECRET="pytest-fixed-secret")

@pytest.fixture
def client(configure):
    from app.main import app
    with TestClient(app) as c:
        yield c

def register_patient(client):
    email=f"p-{uuid.uuid4().hex}@example.test"
    r=client.post('/api/v1/auth/register',json={'email':email,'password':'password123','full_name':'Patient'})
    assert r.status_code==201, r.text
    tok=client.post('/api/v1/auth/login',json={'email':email,'password':'password123'}).json()['access_token']
    return {'Authorization':f'Bearer {tok}'},email

def register_doctor(client, approve=True):
    from app.db import SessionLocal
    from app.models import User
    from app.security import hash_password
    email=f"d-{uuid.uuid4().hex}@example.test"
    r=client.post('/api/v1/auth/register-doctor',json={'email':email,'password':'password123','full_name':'Doctor','license_no':'L1','specialty':'Derm','workplace':'Clinic'})
    assert r.status_code==201, r.text
    if approve:
        with SessionLocal() as db: did=db.query(User).filter_by(email=email).one().id
        admin=make_admin(client)
        assert client.post(f'/api/v1/admin/doctors/{did}/approve',headers=admin).status_code in (200,204)
    tok=client.post('/api/v1/auth/login',json={'email':email,'password':'password123'})
    assert tok.status_code==200, tok.text
    return {'Authorization':f"Bearer {tok.json()['access_token']}"},email

def make_admin(client):
    from app.db import SessionLocal
    from app.models import User
    from app.security import hash_password,create_token
    email=f"a-{uuid.uuid4().hex}@example.test"
    with SessionLocal() as db:
        u=User(email=email,password_hash=hash_password('password123'),full_name='Admin',role='admin',status='active'); db.add(u); db.commit(); db.refresh(u)
        token=create_token(u)
    return {'Authorization':f'Bearer {token}'}

def jpeg(size=(300,300)):
    from PIL import Image
    import io
    b=io.BytesIO(); Image.new('RGB',size,(120,80,40)).save(b,format='JPEG'); return b.getvalue()

def bad_images():
    """Hai tệp nhỏ nhưng nguy hiểm: PNG 400 triệu điểm ảnh (vài trăm KB) và JPEG bị cắt cụt giữa chừng."""
    from PIL import Image
    import io
    b=io.BytesIO(); Image.new('1',(20000,20000)).save(b,format='PNG')
    whole=jpeg((600,600))
    return {'huge':b.getvalue(),'cut':whole[:len(whole)//2]}

def create_case(client, patient):
    r=client.post('/api/v1/cases',headers=patient,json={'lesion_location':'upper_limb','symptoms':[]})
    assert r.status_code==201,r.text
    return r.json()

def upload(client, headers, cid, data=None, typ='dermoscopy', name='a.jpg'):
    return client.post(f'/api/v1/cases/{cid}/images',headers=headers,data={'image_type':typ},files={'file':(name,data or jpeg(),'image/jpeg')})
