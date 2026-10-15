import os
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base,sessionmaker
URL=os.getenv('DATABASE_URL','postgresql+psycopg2://infrascan:infrascan@db:5432/infrascan')
engine=create_engine(URL,pool_pre_ping=True)
Session=sessionmaker(bind=engine)
Base=declarative_base()
def db():
 d=Session()
 try: yield d
 finally: d.close()
