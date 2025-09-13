from fastapi import FastAPI
from pydantic import BaseModel
from scripts.rag_engine import query_rag
from fastapi.middleware.cors import CORSMiddleware
import os
from dotenv import load_dotenv

load_dotenv() #loads values from .env
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

app = FastAPI()

# Allow all origins (for testing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://127.0.0.1:5500"] if using live server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#This defines the type of data we expect, json in the form of "query": "string"
#Then, it converts that json into a python object (QueryRequest object) we can use
class QueryRequest(BaseModel):
    query:str

#Frontend will send a post request to /query, and this function will be called, returning the ai's response w/ sources.
@app.post("/query")
async def query_endpoint(request:QueryRequest):
    result = query_rag(request.query, OPENAI_API_KEY)
    return result
