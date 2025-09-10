import logging

logger = logging.getLogger(__name__)

class LMStudioService:
    def __init__(self):
        self.lms_available = False
        self.model = None
        self._initialize_lm_studio()
    
    def _initialize_lm_studio(self):
        """Initialize LM Studio connection"""
        try:
            import lmstudio as lms
            # Try to connect to LM Studio - you may need to adjust the connection parameters
            # based on your LM Studio setup (host, port, etc.)
            self.model = lms.llm()
            self.lms_available = True
            logger.info("LM Studio initialized successfully")
        except ImportError:
            logger.warning("LM Studio package not installed. Install with: pip install lmstudio")
            self.lms_available = False
        except Exception as e:
            logger.warning(f"Error initializing LM Studio: {str(e)}. Make sure LM Studio is running.")
            self.lms_available = False
    
    def generate_response(self, question: str, context_chunks: list) -> str:
        """Generate response using LM Studio based on question and context chunks"""
        if not self.lms_available:
            return self._generate_fallback_response(question, context_chunks)
        
        try:
            import lmstudio as lms
            
            # Create context from chunks
            context = "\n\n".join([f"Chunk {i+1}: {chunk}" for i, chunk in enumerate(context_chunks)])
            
            # Create prompt
            prompt = f"""Based on the following context chunks from a document, please answer the question.

Context:
{context}

Question: {question}

Please provide a comprehensive answer based on the context provided. If the context doesn't contain enough information to answer the question, please say so."""
            
            # Create a chat session
            chat = lms.Chat("You are a helpful AI assistant that answers questions based on provided document context. Be accurate and cite relevant information from the context.")
            chat.add_user_message(prompt)
            
            # Get response from model
            prediction_stream = self.model.respond_stream(chat)
            
            # Collect the full response
            response_text = ""
            for fragment in prediction_stream:
                response_text += fragment.content
            
            return response_text.strip()
            
        except Exception as e:
            logger.warning(f"Error calling LM Studio: {str(e)}")
            return self._generate_fallback_response(question, context_chunks)
    
    def _generate_fallback_response(self, question: str, context_chunks: list) -> str:
        """Generate a simple fallback response when LM Studio is not available"""
        return f"LM Studio is not available. Here are the relevant chunks for your question '{question}':\n\n" + "\n\n".join([f"Chunk {i+1}: {chunk}" for i, chunk in enumerate(context_chunks)])

# Global instance
lm_studio_service = LMStudioService()
