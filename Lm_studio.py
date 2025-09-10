

# def _call_local_llm(self, prompt: str) -> str:
#         """Call local LLM using LM Studio"""
#         if not self.lms_available:
#             return self._generate_heuristic_context(prompt)
        
#         try:
#             import lmstudio as lms
            
#             # Create a chat session for context generation
#             chat = lms.Chat("You are a helpful AI assistant that generates concise contextual summaries for document chunks.")
#             chat.add_user_message(prompt)
            
#             # Get response from model
#             prediction_stream = self.model.respond_stream(chat)
            
#             # Collect the full response
#             response_text = ""
#             for fragment in prediction_stream:
#                 response_text += fragment.content
            
#             return response_text.strip()
            
#         except Exception as e:
#             logger.warning(f"Error calling LM Studio: {str(e)}")
#             return self._generate_heuristic_context(prompt)