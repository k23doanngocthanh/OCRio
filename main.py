from fastapi import FastAPI, Request, Depends, HTTPException
from config import RouterConfig
app = FastAPI(
    title="Hi",
    description="AI Processing API with OCR, object detection capabilities",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

RouterConfig().include_routers(app, RouterConfig().api_dir, "src.router.api")
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)