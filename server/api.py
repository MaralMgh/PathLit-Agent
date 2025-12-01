from fastapi import FastAPI
from pydantic import BaseModel
from ..main_agent import run_pathlit_query

app = FastAPI()

class Query(BaseModel):
    query:str

@app.post("/chat")
async def chat(q:Query):
    result = await run_pathlit_query(q.query)
    return {"response":result}
