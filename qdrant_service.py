# from qdrant_client import QdrantClient
# from qdrant_client.http import models
# import uuid

# COLLECTION_NAME = "rama"

# client = QdrantClient(
#     url="https://5972a75f-a155-425a-8540-bf84cfc02799.us-west-2-0.aws.cloud.qdrant.io:6333", 
#     api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwiZXhwIjoxNzU4NTYwNjY2fQ.qQx_W7JVhUggcByKd6FS-N-AXWYhQMY1wu1Mm1K9xxA",
# )  

# def init_collection(vector_size=1024): 
#     client.recreate_collection(
#         collection_name=COLLECTION_NAME,
#         vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE)
#     )

# def insert_embeddings(chunks, embeddings):
#     points = [
#         models.PointStruct(
#             id=str(uuid.uuid4()),
#             vector=vector,
#             payload={"text": chunk}
#         )
#         for chunk, vector in zip(chunks, embeddings)
#     ]
#     client.upsert(collection_name=COLLECTION_NAME, points=points)

# def search(query_vector, top_k=5):
#     hits = client.search(
#         collection_name=COLLECTION_NAME,
#         query_vector=query_vector,
#         limit=top_k
#     )
#     return [hit.payload["text"] for hit in hits]


import os
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import UnexpectedResponse
import uuid
import logging
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

COLLECTION_NAME = "rama"
load_dotenv()

client = QdrantClient(
   url=os.getenv("QDRANT_URL"),
   api_key=os.getenv("QDRANT_API_KEY")
)  

def init_collection(vector_size=1024): 
    """Initialize collection only if it doesn't exist"""
    try:
        # Check if collection exists
        collections = client.get_collections()
        collection_names = [col.name for col in collections.collections]
        
        if COLLECTION_NAME not in collection_names:
            # Collection doesn't exist, create it
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE)
            )
            logger.info(f"Created new collection: {COLLECTION_NAME}")
        else:
            logger.info(f"Collection {COLLECTION_NAME} already exists, skipping creation")
            
    except Exception as e:
        logger.error(f"Error initializing collection: {str(e)}")
        # If there's an error, try to recreate (fallback)
        try:
            client.recreate_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE)
            )
            logger.info(f"Recreated collection: {COLLECTION_NAME}")
        except Exception as recreate_error:
            logger.error(f"Failed to recreate collection: {str(recreate_error)}")
            raise

def insert_embeddings(chunks, embeddings):
    points = [
        models.PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={"text": chunk}
        )
        for chunk, vector in zip(chunks, embeddings)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)

def search(query_vector, top_k=5):
    hits = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=top_k
    )
    return [hit.payload["text"] for hit in hits]

def delete_collection():
    """Delete the collection (useful for testing or reset)"""
    try:
        client.delete_collection(collection_name=COLLECTION_NAME)
        logger.info(f"Deleted collection: {COLLECTION_NAME}")
    except Exception as e:
        logger.error(f"Error deleting collection: {str(e)}")

def get_collection_info():
    """Get information about the collection"""
    try:
        info = client.get_collection(collection_name=COLLECTION_NAME)
        return {
            "name": COLLECTION_NAME,
            "points_count": info.points_count,
            "vectors_count": info.vectors_count,
            "status": info.status
        }
    except Exception as e:
        logger.error(f"Error getting collection info: {str(e)}")
        return None