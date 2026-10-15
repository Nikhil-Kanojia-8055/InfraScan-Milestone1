import os,uuid,cv2,numpy as np
from fastapi import APIRouter,Depends,HTTPException,UploadFile,File
from pydantic import BaseModel,EmailStr
from sqlalchemy.orm import Session
from passlib.context import CryptContext
from jose import jwt,JWTError
from .db import db
from .models import User,Asset,Inspection,Image
router=APIRouter(); pwd=CryptContext(schemes=['bcrypt'],deprecated='auto'); SECRET=os.getenv('JWT_SECRET','dev-secret'); UP=os.getenv('UPLOAD_DIR','/app/uploads')
class Auth(BaseModel): name:str='User'; email:EmailStr; password:str; role:str='INFRA_INSPECTOR'
class Login(BaseModel): email:EmailStr; password:str
class AssetIn(BaseModel): infrastructure_id:str; name:str; infrastructure_type:str; location:str; latitude:float|None=None; longitude:float|None=None; construction_year:int|None=None; material_type:str|None=None; responsible_department:str|None=None; inspection_frequency:str|None=None; maintenance_history:str|None=None
class InspIn(BaseModel): asset_id:int; notes:str|None=None
def token(u): return jwt.encode({'sub':str(u.id),'role':u.role},SECRET,algorithm='HS256')
def user(t: str|None, s:Session):
 if not t: raise HTTPException(401,'Login required')
 try: uid=int(jwt.decode(t,SECRET,algorithms=['HS256'])['sub'])
 except (JWTError,ValueError,TypeError): raise HTTPException(401,'Invalid token')
 u=s.get(User,uid)
 if not u: raise HTTPException(401,'Invalid user')
 return u
from fastapi.security import HTTPBearer,HTTPAuthorizationCredentials
bearer=HTTPBearer()
def current(c:HTTPAuthorizationCredentials=Depends(bearer),s:Session=Depends(db)): return user(c.credentials,s)
@router.post('/auth/register')
def register(x:Auth,s:Session=Depends(db)):
 if s.query(User).filter_by(email=x.email).first(): raise HTTPException(409,'Email exists')
 u=User(name=x.name,email=x.email,password=pwd.hash(x.password),role=x.role); s.add(u); s.commit(); s.refresh(u); return {'id':u.id,'name':u.name,'email':u.email,'role':u.role}
@router.post('/auth/login')
def login(x:Login,s:Session=Depends(db)):
 u=s.query(User).filter_by(email=x.email).first()
 if not u or not pwd.verify(x.password,u.password): raise HTTPException(401,'Invalid credentials')
 return {'access_token':token(u),'token_type':'bearer'}
@router.get('/auth/me')
def me(u=Depends(current)): return {'id':u.id,'name':u.name,'email':u.email,'role':u.role}
@router.post('/assets')
def add_asset(x:AssetIn,s:Session=Depends(db),u=Depends(current)):
 if s.query(Asset).filter_by(infrastructure_id=x.infrastructure_id).first(): raise HTTPException(409,'Infrastructure ID exists')
 a=Asset(**x.model_dump()); s.add(a); s.commit(); s.refresh(a); return a.__dict__
@router.get('/assets')
def assets(s:Session=Depends(db),u=Depends(current)): return [{k:v for k,v in a.__dict__.items() if not k.startswith('_')} for a in s.query(Asset).all()]
@router.post('/inspections')
def inspection(x:InspIn,s:Session=Depends(db),u=Depends(current)):
 if not s.get(Asset,x.asset_id): raise HTTPException(404,'Asset not found')
 i=Inspection(inspection_id='INSP-'+uuid.uuid4().hex[:10].upper(),asset_id=x.asset_id,inspector_id=u.id,notes=x.notes); s.add(i); s.commit(); s.refresh(i); return {'id':i.id,'inspection_id':i.inspection_id,'asset_id':i.asset_id,'status':i.status}
@router.post('/images/inspection/{inspection_id}/upload')
async def upload(inspection_id:int,file:UploadFile=File(...),s:Session=Depends(db),u=Depends(current)):
 i=s.get(Inspection,inspection_id)
 if not i: raise HTTPException(404,'Inspection not found')
 if file.content_type not in {'image/jpeg','image/png','image/webp'}: raise HTTPException(400,'Use JPEG, PNG or WEBP')
 data=await file.read()
 if len(data)>10*1024*1024: raise HTTPException(413,'Max 10 MB')
 ext=os.path.splitext(file.filename or '.jpg')[1].lower() or '.jpg'; key=uuid.uuid4().hex
 op=f'{UP}/original/{key}{ext}'; pp=f'{UP}/processed/{key}.jpg'; os.makedirs(os.path.dirname(op),exist_ok=True); os.makedirs(os.path.dirname(pp),exist_ok=True); open(op,'wb').write(data)
 img=cv2.imread(op)
 if img is None: raise HTTPException(400,'Invalid image')
 h,w=img.shape[:2]; gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); blur=float(cv2.Laplacian(gray,cv2.CV_64F).var()); bright=float(np.mean(gray)); reasons=[]
 if w<640 or h<480: reasons.append('low resolution')
 if blur<50: reasons.append('possibly blurry')
 if bright<35: reasons.append('possibly dark')
 resized=cv2.resize(img,(1024,768)); lab=cv2.cvtColor(resized,cv2.COLOR_BGR2LAB); l,a,b=cv2.split(lab); l=cv2.createCLAHE(2.0,(8,8)).apply(l); out=cv2.cvtColor(cv2.merge([l,a,b]),cv2.COLOR_LAB2BGR); cv2.imwrite(pp,out)
 rec=Image(inspection_id=i.id,filename=file.filename,path=op,processed_path=pp,content_type=file.content_type,width=w,height=h,size=len(data),blur=blur,brightness=bright,quality='PASS' if not reasons else 'REVIEW',message='; '.join(reasons) or 'Image quality acceptable'); s.add(rec); i.status='IMAGE_UPLOADED'; s.commit(); s.refresh(rec)
 return {'image_id':rec.id,'quality':rec.quality,'message':rec.message,'blur_score':round(blur,2),'brightness_score':round(bright,2),'original_url':'/media/original/'+key+ext,'processed_url':'/media/processed/'+key+'.jpg'}
