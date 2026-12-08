from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from .db import Base,engine
from .routes import router
from .report_routes import router as report_router
Base.metadata.create_all(bind=engine)
app=FastAPI(title='InfraScan API',version='1.0')
app.add_middleware(CORSMiddleware,allow_origins=['http://localhost:5173','http://localhost:5174'],allow_methods=['*'],allow_headers=['*'])
app.mount('/media',StaticFiles(directory='uploads'),name='media')
app.include_router(router,prefix='/api')
app.include_router(report_router,prefix='/api')
@app.get('/api/health')
def health(): return {'status':'ok','milestone':1}
