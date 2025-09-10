from fastapi import FastAPI, UploadFile, File
import os
from utils import chunk_text, pdf_to_text
from utils import get_embeddings
from qdrant_service import init_collection, insert_embeddings, search
from lm_studio_service import lm_studio_service

app = FastAPI(title="PDF QA with Qdrant")

# Init Qdrant collection (size must match model’s embedding dim, e5-large = 1024)
init_collection(vector_size=1024)

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    file_path = f"temp_{file.filename}"
    with open(file_path, "wb") as f:
        f.write(await file.read())

    # PDF → text
    text = pdf_to_text(file_path)
    os.remove(file_path)

    # Chunking (simple: split by paragraphs for now)
    chunks = chunk_text(text, chunk_size=500, chunk_overlap=100)
    # breakpoint()

    # Embeddings
    embeddings = get_embeddings(chunks)

    # Store in Qdrant
    insert_embeddings(chunks, embeddings)

    return {"message": f"Inserted {len(chunks)} chunks into Qdrant."}


@app.post("/ask")
async def ask_question(question: str):
    # Get embeddings for the question
    query_vec = get_embeddings([question])[0]
    
    # Search for relevant chunks
    relevant_chunks = search(query_vec, top_k=5)
    
    # Generate response using LM Studio
    llm_response = lm_studio_service.generate_response(question, relevant_chunks)
    
    return {
        "question": question,
        "llm_response": llm_response,
        "relevant_chunks": relevant_chunks,
        "num_chunks_used": len(relevant_chunks)
    }


@app.get("/health")
async def health_check():
    """Check the health of the application and LM Studio connection"""
    return {
        "status": "healthy",
        "lm_studio_available": lm_studio_service.lms_available,
        "message": "LM Studio is ready" if lm_studio_service.lms_available else "LM Studio not available - using fallback responses"
    }


# @app.get("/sample")
# async def sample_endpoint():

#     print("i am 1")
#     print("i am 2")
#     breakpoint()
#     print("i am 3")
#     print("i am 4")
#     print("i am 5")
#     print("i am 6")
#     return {"message": "This is a sample endpoint."}