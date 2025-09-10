import pdfplumber
import torch
from transformers import AutoTokenizer, AutoModel

def pdf_to_text(pdf_path: str) -> str:
    """Extract text from PDF using pdfplumber"""
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
            text += "\n"
    return text.strip()


# Load HuggingFace model
MODEL_NAME = "intfloat/e5-large"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to("cuda" if torch.cuda.is_available() else "cpu")

def get_embeddings(texts):
    """Compute embeddings for list of texts"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)

    with torch.no_grad():
        embeddings = model(**inputs).last_hidden_state[:, 0, :]  # CLS pooling
    return embeddings.cpu().numpy()




def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100):
    """
    Split text into chunks with overlap.
    - chunk_size: number of characters in each chunk
    - chunk_overlap: number of characters to overlap between chunks
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += (chunk_size - chunk_overlap)

    return chunks

