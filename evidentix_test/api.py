import os
from typing import Optional
from fastapi import FastAPI, Query
from pydantic import BaseModel
from src.pipeline import run


class ExtractResponse(BaseModel):
    count: int
    products: list


app = FastAPI(title="Product Extractor API")


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/extract", response_model=ExtractResponse)
def extract(url: str, mode: str = Query("gpt", enum=["gpt", "local"]), limit: int = 20, model_dir: Optional[str] = None):
    products = run(url, mode=mode, limit=limit, model_dir=model_dir if mode == "local" else None)
    return ExtractResponse(count=len(products), products=products)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))


