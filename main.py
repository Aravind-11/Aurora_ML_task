import os
import httpx
import chromadb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv
from typing import List, Dict
import logging
import asyncio
import json
from pathlib import Path
from contextlib import asynccontextmanager
from sentence_transformers import SentenceTransformer

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize clients
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Initialize embedding model (local, no API needed!)
logger.info("Loading embedding model...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
logger.info("Embedding model loaded")

# Initialize ChromaDB
chroma_client = chromadb.Client()
collection = None

# Cache configuration
CACHE_FILE = Path("messages_cache.json")

# Request/Response models
class QuestionRequest(BaseModel):
    question: str

class AnswerResponse(BaseModel):
    answer: str

# Aurora API configuration
AURORA_API_URL = os.getenv("AURORA_API_URL", "https://november7-730026606190.europe-west1.run.app")


async def fetch_all_messages() -> List[Dict]:
    """Fetch all messages from Aurora API with caching and resilient error handling"""
    
    # Try to load from cache first
    if CACHE_FILE.exists():
        logger.info("Loading messages from cache...")
        try:
            with open(CACHE_FILE, 'r') as f:
                cached_messages = json.load(f)
                logger.info(f"Loaded {len(cached_messages)} messages from cache")
                return cached_messages
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}. Fetching from API...")
    
    # Fetch from API
    all_messages = []
    skip = 0
    limit = 100
    consecutive_failures = 0
    max_consecutive_failures = 2
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        while True:
            try:
                response = await client.get(
                    f"{AURORA_API_URL}/messages/",
                    params={"skip": skip, "limit": limit}
                )
                response.raise_for_status()
                data = response.json()
                
                items = data.get("items", [])
                if not items:
                    logger.info("No more items to fetch")
                    break
                
                all_messages.extend(items)
                logger.info(f"Fetched {len(items)} messages (total: {len(all_messages)})")
                consecutive_failures = 0  # Reset on success
                
                # Check if we've fetched all messages
                total = data.get("total", 0)
                if total > 0 and len(all_messages) >= total:
                    logger.info(f"Fetched all {total} messages")
                    break
                
                skip += limit
                await asyncio.sleep(0.5)
                
            except httpx.HTTPStatusError as e:
                consecutive_failures += 1
                status_code = e.response.status_code
                
                # Handle various error codes gracefully
                if status_code in [400, 401, 402, 403, 429]:
                    logger.warning(
                        f"API error {status_code} at skip={skip}. "
                        f"Collected {len(all_messages)} messages so far."
                    )
                    
                    # If we have some messages, stop and use them
                    if len(all_messages) > 0:
                        logger.info(f"Stopping pagination. Using {len(all_messages)} messages.")
                        break
                    
                    # If no messages yet and not too many failures, retry
                    if consecutive_failures < max_consecutive_failures:
                        logger.info(f"Retrying after delay... (attempt {consecutive_failures})")
                        await asyncio.sleep(3)
                        continue
                    else:
                        logger.error("Too many consecutive failures with no data")
                        break
                else:
                    logger.error(f"HTTP error {status_code}: {e}")
                    if len(all_messages) > 0:
                        logger.info(f"Using {len(all_messages)} messages fetched before error")
                        break
                    raise
                    
            except Exception as e:
                logger.error(f"Unexpected error fetching messages: {e}")
                if len(all_messages) > 0:
                    logger.info(f"Continuing with {len(all_messages)} messages")
                    break
                raise
    
    # Save to cache if we got any messages
    if all_messages:
        try:
            with open(CACHE_FILE, 'w') as f:
                json.dump(all_messages, f, indent=2)
            logger.info(f"Cached {len(all_messages)} messages to {CACHE_FILE}")
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")
    else:
        logger.error("Failed to fetch any messages from API")
        raise Exception("No messages could be fetched. API may be unavailable.")
    
    logger.info(f"Successfully fetched {len(all_messages)} messages total")
    return all_messages


def create_embeddings(texts: List[str]) -> List[List[float]]:
    """Create embeddings using local Sentence Transformers model"""
    try:
        logger.info(f"Creating embeddings for {len(texts)} texts...")
        embeddings = embedding_model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()
    except Exception as e:
        logger.error(f"Error creating embeddings: {e}")
        raise


async def initialize_vector_store():
    """Initialize vector store with all messages"""
    global collection
    
    try:
        # Delete existing collection if it exists
        try:
            chroma_client.delete_collection("messages")
        except:
            pass
        
        # Create new collection
        collection = chroma_client.create_collection(
            name="messages",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Fetch all messages
        messages = await fetch_all_messages()
        
        if not messages:
            logger.warning("No messages found in Aurora API")
            return
        
        # Prepare data for vector store
        documents = []
        metadatas = []
        ids = []
        
        for msg in messages:
            # Create a rich document text combining all relevant info
            doc_text = f"User: {msg['user_name']} (ID: {msg['user_id']})\n"
            doc_text += f"Time: {msg['timestamp']}\n"
            doc_text += f"Message: {msg['message']}"
            
            documents.append(doc_text)
            metadatas.append({
                "user_id": msg["user_id"],
                "user_name": msg["user_name"],
                "timestamp": msg["timestamp"],
                "message": msg["message"]
            })
            ids.append(msg["id"])
        
        # Create embeddings in batches
        batch_size = 100
        all_embeddings = []
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            embeddings = create_embeddings(batch)
            all_embeddings.extend(embeddings)
            logger.info(f"Created embeddings for batch {i//batch_size + 1}/{(len(documents)-1)//batch_size + 1}")
        
        # Add to ChromaDB
        collection.add(
            documents=documents,
            embeddings=all_embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        logger.info(f"Vector store initialized with {len(documents)} documents")
        
    except Exception as e:
        logger.error(f"Error initializing vector store: {e}")
        raise


def retrieve_relevant_messages(question: str, n_results: int = 10) -> List[Dict]:
    """Retrieve relevant messages using semantic search"""
    try:
        # Create embedding for question
        question_embedding = create_embeddings([question])[0]
        
        # Query ChromaDB
        results = collection.query(
            query_embeddings=[question_embedding],
            n_results=n_results
        )
        
        # Format results
        relevant_messages = []
        for i in range(len(results['ids'][0])):
            relevant_messages.append({
                "id": results['ids'][0][i],
                "document": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                "distance": results['distances'][0][i] if 'distances' in results else None
            })
        
        return relevant_messages
        
    except Exception as e:
        logger.error(f"Error retrieving messages: {e}")
        raise


def generate_answer(question: str, context_messages: List[Dict]) -> str:
    """Generate answer using Groq LLM"""
    try:
        # Build context from retrieved messages
        context = "Here are relevant messages from members:\n\n"
        for msg in context_messages:
            context += f"{msg['document']}\n\n---\n\n"
        
        # Create prompt
        prompt = f"""Based on the following member messages, answer the question accurately and concisely.

{context}

Question: {question}

Instructions:
- Provide a direct, specific answer based on the messages
- If the information is not available in the messages, say "I don't have enough information to answer that question"
- Be concise but complete
- Include relevant names and details when appropriate

Answer:"""
        
        # Call Groq API
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based solely on the provided context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=500
        )
        
        answer = response.choices[0].message.content.strip()
        return answer
        
    except Exception as e:
        logger.error(f"Error generating answer: {e}")
        raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events"""
    # Startup
    logger.info("Initializing vector store...")
    await initialize_vector_store()
    logger.info("Server ready!")
    yield
    # Shutdown
    logger.info("Shutting down...")


# Initialize FastAPI with lifespan
app = FastAPI(
    title="Aurora QA System",
    description="Question-answering system for member messages using RAG",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "ok",
        "message": "Aurora QA System is running",
        "endpoints": {
            "ask": "/ask (POST)",
            "health": "/health (GET)",
            "reload": "/reload (POST)"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "vector_store": "initialized" if collection is not None else "not initialized"
    }


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """
    Answer a natural language question about member data
    
    Example questions:
    - "When is Layla planning her trip to London?"
    - "How many cars does Vikram Desai have?"
    - "What are Amira's favorite restaurants?"
    """
    if collection is None:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    
    try:
        # Retrieve relevant messages
        logger.info(f"Processing question: {request.question}")
        relevant_messages = retrieve_relevant_messages(request.question, n_results=10)
        
        if not relevant_messages:
            return AnswerResponse(answer="No relevant information found.")
        
        # Generate answer using LLM
        answer = generate_answer(request.question, relevant_messages)
        logger.info(f"Generated answer: {answer}")
        
        return AnswerResponse(answer=answer)
        
    except Exception as e:
        logger.error(f"Error processing question: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")


@app.post("/reload")
async def reload_data(clear_cache: bool = False):
    """Reload data from Aurora API and reinitialize vector store"""
    try:
        if clear_cache and CACHE_FILE.exists():
            CACHE_FILE.unlink()
            logger.info("Cache cleared")
        
        await initialize_vector_store()
        return {"status": "success", "message": "Vector store reloaded"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reloading data: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)