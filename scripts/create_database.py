from langchain_community.document_loaders.pdf import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema.document import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores.chroma import Chroma
import argparse
import os
from dotenv import load_dotenv
import shutil

load_dotenv() #loads values from .env
DATA_PATH = "data"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CHROMA_PATH = "chroma"
BATCH_SIZE = 5000

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Reset the database.")
    args = parser.parse_args()
    if args.reset:
        print("Clearing database")
        clear_database()
    #Create/update the db
    documents = load_documents()
    chunks = split_documents(documents)
    add_to_chroma(chunks)

#Loads the documents we have
#Each doc contains text content of each page of pdf and metadata abt source and page number
def load_documents():
    document_loader = PyPDFDirectoryLoader(DATA_PATH)
    return document_loader.load()

def split_documents(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=80,
            length_function=len,
            separators = [r"\n\n", r"\n", r"\s", ""],
            is_separator_regex=True,
        )
    #Splits each document into smaller chunks
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks

def get_embedding_function():
    #Function returns the embedding function, in this case we are using open ai embeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-ada-002", openai_api_key=OPENAI_API_KEY)
    return embeddings

def add_to_chroma(chunks:list[Document]):
    db = Chroma(
        persist_directory=CHROMA_PATH, embedding_function=get_embedding_function()
    )
    
    #Gives each chunk an id
    chunks_with_ids = calculate_chunk_ids(chunks)

    #Retrieves the ids of all documents currently stored in the database as a dictionary:
    # "ids": {"doc1", "doc2", "doc3"}
    existing_items = db.get(include=[])
    existing_ids = set(existing_items["ids"])
    print(f"Number of existing docs in DB: {len(existing_ids)}")

    new_chunks = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)

    if len(new_chunks):
        #Adds the new chunks
        print(f"Adding new documents: {len(new_chunks)}")
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        for i in range(0, len(new_chunks), BATCH_SIZE):
            batch_chunks = new_chunks[i:i+BATCH_SIZE]
            batch_ids = new_chunk_ids[i:i+BATCH_SIZE];
            db.add_documents(batch_chunks, id=batch_ids)
        #Saves to disk
        db.persist()
    else:
        print("No new documents to add")

#This function adds an id to the metadata of each chunk
def calculate_chunk_ids(chunks):
    last_page_id=None
    current_chunk_index=0

    for chunk in chunks:
        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        current_page_id = f"{source}:{page}"

        # If we are on the same page, increment the chunk index by 1, otherwise, reset the chunk counter
        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0
        
        chunk_id = f"{current_page_id}:{current_chunk_index}"
        last_page_id = current_page_id

        chunk.metadata["id"] = chunk_id

    return chunks;

def clear_database():
    #If CHROMA_PATH exists, remove the chroma database from the disk
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)