from datetime import datetime
from sqlalchemy import Column,Integer,String,Float,Text,DateTime,ForeignKey
from sqlalchemy.orm import relationship
from .db import Base
class User(Base):
 __tablename__='users'; id=Column(Integer,primary_key=True); name=Column(String); email=Column(String,unique=True,index=True); password=Column(String); role=Column(String,default='INFRA_INSPECTOR'); created=Column(DateTime,default=datetime.utcnow)
class Asset(Base):
 __tablename__='assets'; id=Column(Integer,primary_key=True); infrastructure_id=Column(String,unique=True); name=Column(String); infrastructure_type=Column(String); location=Column(String); latitude=Column(Float); longitude=Column(Float); construction_year=Column(Integer); material_type=Column(String); responsible_department=Column(String); inspection_frequency=Column(String); maintenance_history=Column(Text); inspections=relationship('Inspection',cascade='all,delete-orphan')
class Inspection(Base):
 __tablename__='inspections'; id=Column(Integer,primary_key=True); inspection_id=Column(String,unique=True); asset_id=Column(Integer,ForeignKey('assets.id')); inspector_id=Column(Integer,ForeignKey('users.id')); inspection_date=Column(DateTime,default=datetime.utcnow); status=Column(String,default='CREATED'); notes=Column(Text); images=relationship('Image',cascade='all,delete-orphan')
class Image(Base):
 __tablename__='images'; id=Column(Integer,primary_key=True); inspection_id=Column(Integer,ForeignKey('inspections.id')); filename=Column(String); path=Column(String); processed_path=Column(String); content_type=Column(String); width=Column(Integer); height=Column(Integer); size=Column(Integer); blur=Column(Float); brightness=Column(Float); quality=Column(String); message=Column(String)
