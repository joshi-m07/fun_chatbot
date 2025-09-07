from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_qdrant import QdrantVectorStore
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain.tools import BaseTool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.messages import HumanMessage, AIMessage
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, AsyncGenerator, Optional, Type, Any
import os
import io
import tempfile
import uuid
import json
import asyncio
from datetime import datetime
from dotenv import load_dotenv

# File processing imports
import PyPDF2
from PIL import Image
import pandas as pd

load_dotenv()

# Configuration
GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = "agentic_rag_collection"

# Validate environment variables
if not all([GOOGLE_API_KEY, QDRANT_URL, QDRANT_API_KEY]):
    raise ValueError("Missing required environment variables: GEMINI_API_KEY, QDRANT_URL, QDRANT_API_KEY")

# Initialize embeddings and LLMs
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001", 
    google_api_key=GOOGLE_API_KEY
)

base_llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.7
)

streaming_llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.7,
    streaming=True
)

# Initialize Qdrant client
qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    prefer_grpc=True
)

app = FastAPI(title="ChatPie - Agentic RAG Chatbot with URL Summarization")

class QdrantRAGProcessor:
    def __init__(self):
        self.chunks_storage = {}
        self.qdrant_client = qdrant_client
        self.collection_name = COLLECTION_NAME
        self.vector_store = None
        self.retriever_chain = None
        self._initialize_qdrant_collection()
    
    def _initialize_qdrant_collection(self):
        """Initialize Qdrant Cloud collection"""
        try:
            collections = self.qdrant_client.get_collections().collections
            collection_exists = any(c.name == self.collection_name for c in collections)
            
            if not collection_exists:
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=768,
                        distance=Distance.COSINE
                    )
                )
                print(f"✅ Created Qdrant collection: {self.collection_name}")
            else:
                print(f"✅ Using existing Qdrant collection: {self.collection_name}")
            
            self.vector_store = QdrantVectorStore(
                client=self.qdrant_client,
                collection_name=self.collection_name,
                embedding=embeddings
            )
            
            self._create_retriever_chain()
            
        except Exception as e:
            print(f"❌ Error initializing Qdrant: {str(e)}")
            raise e
    
    def _create_retriever_chain(self):
        """Create retriever chain for RAG"""
        try:
            prompt_template = """
            You are ChatPie, an intelligent assistant that provides accurate answers based on retrieved context.
            
            Context from knowledge base:
            {context}
            
            Question: {question}
            
            Instructions:
            - Use the provided context to answer the question accurately
            - If the context doesn't contain enough information, say so clearly
            - Provide detailed and helpful responses
            - Cite relevant information from the context when possible
            
            Answer:"""

            PROMPT = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )

            self.retriever_chain = RetrievalQA.from_chain_type(
                llm=base_llm,
                chain_type="stuff",
                retriever=self.vector_store.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 5}
                ),
                chain_type_kwargs={"prompt": PROMPT},
                return_source_documents=True
            )
            print("✅ Retriever chain initialized")
            
        except Exception as e:
            print(f"❌ Error creating retriever chain: {str(e)}")

    def process_pdf(self, file_content: bytes, filename: str) -> str:
        """Extract text from PDF"""
        try:
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            return f"Error processing PDF {filename}: {str(e)}"

    def process_text_file(self, file_content: bytes, filename: str) -> str:
        """Process text files"""
        try:
            return file_content.decode('utf-8')
        except Exception as e:
            return f"Error processing text file {filename}: {str(e)}"

    def store_embeddings_in_qdrant(self, text: str, source: str, content_type: str) -> int:
        """Store embeddings in Qdrant"""
        try:
            # Split text into chunks
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " "]
            )
            
            chunks = splitter.split_text(text)
            self.chunks_storage[source] = chunks
            
            texts = chunks
            metadatas = []
            ids = []
            
            for i, chunk in enumerate(chunks):
                metadatas.append({
                    "source": source,
                    "content_type": content_type,
                    "chunk_id": i,
                    "chunk_index": i,
                    "total_chunks": len(chunks)
                })
                ids.append(str(uuid.uuid4()))
            
            self.vector_store.add_texts(
                texts=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            print(f"✅ Stored {len(chunks)} chunks for {source}")
            return len(chunks)
        except Exception as e:
            print(f"❌ Error storing embeddings: {str(e)}")
            return 0

# Initialize processor
rag_processor = QdrantRAGProcessor()

# Agentic RAG Tools
class DocumentSearchTool(BaseTool):
    name: str = "document_search"
    description: str = """
    Search through uploaded documents using semantic similarity to find relevant information.
    
    Use this tool when you need to:
    - Find specific information from uploaded files
    - Answer questions about document content
    - Retrieve relevant passages from the knowledge base
    
    Input: A clear search query or question about the documents.
    Output: Relevant information from the document collection with source citations.
    """
    
    def _run(self, query: str) -> str:
        """Search documents using retriever chain"""
        try:
            if not rag_processor.retriever_chain:
                return "No documents available in the knowledge base. Please upload some documents first to enable document search."
            
            result = rag_processor.retriever_chain.invoke({"query": query})
            
            answer = result.get("result", "No answer found")
            source_docs = result.get("source_documents", [])
            
            if source_docs:
                sources = set()
                for doc in source_docs:
                    source_info = doc.metadata.get("source", "unknown")
                    sources.add(source_info)
                
                sources_text = f"\n\n📚 Sources: {', '.join(list(sources)[:3])}"
                return answer + sources_text
            
            return answer
            
        except Exception as e:
            return f"Error searching documents: {str(e)}"
    
    async def _arun(self, query: str) -> str:
        return self._run(query)

class URLSummarizerTool(BaseTool):
    name: str = "url_summarizer"
    description: str = """
    Fetch and summarize content from any URL/website.
    
    Use this tool when users provide:
    - Website URLs to summarize
    - Links to articles, blogs, or web pages  
    - Web resources they want analyzed
    
    Input: A valid URL (with or without http/https prefix).
    Output: Comprehensive summary of the webpage content.
    """
    
    def _run(self, url: str) -> str:
        """Fetch and summarize URL content"""
        try:
            # Clean and validate URL
            if not url.startswith(('http://', 'https://')):
                url = 'https://' + url
            
            print(f"🌐 Fetching and summarizing: {url}")
            
            # Fetch webpage content
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()
            
            # Parse and clean HTML
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove unwanted elements
            for element in soup(['script', 'style', 'nav', 'header', 'footer', 
                               'aside', 'form', 'button', 'input', 'select', 'iframe']):
                element.decompose()
            
            # Extract meaningful content
            title = soup.find('title')
            title_text = title.get_text(strip=True) if title else "No title found"
            
            # Get main content
            main_content = soup.find('main') or soup.find('article') or soup.find('div', class_=['content', 'main-content', 'post-content']) or soup.find('body')
            if main_content:
                content_text = main_content.get_text(separator='\n', strip=True)
            else:
                content_text = soup.get_text(separator='\n', strip=True)
            
            # Clean up text
            lines = [line.strip() for line in content_text.split('\n') if line.strip() and len(line.strip()) > 10]
            clean_text = '\n'.join(lines)
            
            # Truncate if too long
            if len(clean_text) > 8000:
                clean_text = clean_text[:8000] + "...[content truncated for length]"
            
            # Create summarization prompt
            summary_prompt = f"""
            Please provide a comprehensive summary of the following webpage content:
            
            Title: {title_text}
            URL: {url}
            
            Content:
            {clean_text}
            
            Instructions:
            - Provide a clear, well-structured summary
            - Include key points and main ideas
            - Mention the website/source
            - Keep it informative but concise
            - If it's an article, include main arguments
            - If it's a company page, include services/products
            - Highlight any important dates, numbers, or facts
            
            Summary:"""
            
            # Get summary from LLM
            response_msg = base_llm.invoke([HumanMessage(content=summary_prompt)])
            summary = response_msg.content
            
            # Add metadata
            final_summary = f"""🌐 **URL Summary**

📄 **Title:** {title_text}
🔗 **Source:** {url}

📝 **Summary:**
{summary}

📅 **Processed:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"""
            
            return final_summary
            
        except requests.RequestException as e:
            return f"❌ Error fetching URL {url}: Failed to connect or retrieve content. Please check the URL and try again."
        except Exception as e:
            return f"❌ Error processing URL {url}: {str(e)}"
    
    async def _arun(self, url: str) -> str:
        return self._run(url)

class KnowledgeBaseTool(BaseTool):
    name: str = "knowledge_base_status"
    description: str = """
    Get information about the current knowledge base status and available documents.
    
    Use this tool when users ask about:
    - What files are loaded in the system
    - System status and capabilities
    - Available documents for search
    - Knowledge base statistics
    
    Input: Question about system status or available documents.
    Output: Comprehensive information about the knowledge base.
    """
    
    def _run(self, query: str) -> str:
        try:
            total_files = len(rag_processor.chunks_storage)
            
            if total_files == 0:
                return """📋 **Knowledge Base Status**
                
🔴 **Status:** Empty - No documents loaded
                
**To get started:**
1. Upload PDF files, text documents, or other supported formats
2. Process URLs for web content analysis
3. The system will automatically process and index content
4. Then you can search through the content and ask questions

**Capabilities:**
- Semantic document search
- Question answering over your documents
- URL content summarization
- Multi-document information synthesis
- Source attribution and citations

I'm ready to help once you upload some documents or provide URLs to analyze! 🚀"""
            
            files_info = []
            total_chunks = 0
            
            for source, chunks in rag_processor.chunks_storage.items():
                files_info.append(f"  📄 {source}: {len(chunks)} chunks")
                total_chunks += len(chunks)
            
            status_info = f"""📋 **Knowledge Base Status**

🟢 **Status:** Active and ready
📊 **Statistics:** {total_files} documents, {total_chunks} searchable chunks

**📂 Available Documents:**
{chr(10).join(files_info)}

**🎯 What I can help with:**
- Search through all your documents
- Answer questions about specific content  
- Find information across multiple files
- Provide summaries and analysis
- Cross-reference information between documents
- Summarize and analyze web URLs

Ask me anything about your uploaded content or provide URLs to analyze! 💬"""
            
            return status_info
            
        except Exception as e:
            return f"Error checking knowledge base: {str(e)}"
    
    async def _arun(self, query: str) -> str:
        return self._run(query)

class AnalysisTool(BaseTool):
    name: str = "content_analysis"
    description: str = """
    Perform analysis and synthesis of information from the knowledge base.
    
    Use this tool when users want:
    - Summaries of documents or topics
    - Comparative analysis between documents
    - Synthesis of information from multiple sources
    - Thematic analysis or pattern identification
    
    Input: Analysis request or synthesis question.
    Output: Analytical insights based on the knowledge base.
    """
    
    def _run(self, query: str) -> str:
        try:
            if not rag_processor.retriever_chain:
                return "Cannot perform analysis - no documents available. Please upload documents first."
            
            # Search for relevant content
            result = rag_processor.retriever_chain.invoke({"query": query})
            context = result.get("result", "")
            source_docs = result.get("source_documents", [])
            
            # Create analysis prompt
            analysis_prompt = f"""
            Based on the following context from the knowledge base, provide a comprehensive analysis:
            
            Context: {context}
            
            Analysis Request: {query}
            
            Please provide:
            1. Key insights and findings
            2. Patterns or themes identified
            3. Synthesis of information
            4. Any relevant conclusions
            
            Analysis:"""
            
            analysis_result = base_llm.invoke([HumanMessage(content=analysis_prompt)])
            
            if source_docs:
                sources = set()
                for doc in source_docs:
                    source_info = doc.metadata.get("source", "unknown")
                    sources.add(source_info)
                
                sources_text = f"\n\n📚 Analysis based on: {', '.join(list(sources)[:5])}"
                return analysis_result.content + sources_text
            
            return analysis_result.content
            
        except Exception as e:
            return f"Error performing analysis: {str(e)}"
    
    async def _arun(self, query: str) -> str:
        return self._run(query)

# Initialize tools
document_search_tool = DocumentSearchTool()
url_summarizer_tool = URLSummarizerTool()
knowledge_base_tool = KnowledgeBaseTool()
analysis_tool = AnalysisTool()

tools = [document_search_tool, url_summarizer_tool, knowledge_base_tool, analysis_tool]

# Agentic RAG Chatbot
class AgenticRAGChatbot:
    def __init__(self):
        self.llm = base_llm
        self.tools = tools
        
        # Bind tools to LLM
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        
        # Create agent prompt
        self.agent_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are ChatPie, an intelligent Agentic RAG (Retrieval-Augmented Generation) chatbot. You are equipped with multiple specialized tools to help users interact with their document knowledge base and analyze web content.

🧠 **Your Core Capabilities:**
- Intelligent tool selection and reasoning
- Multi-step problem solving
- Document search and analysis
- URL content summarization
- Knowledge synthesis across sources
- Context-aware responses

🔧 **Available Tools:**
- `document_search`: Search through uploaded documents for specific information
- `url_summarizer`: Fetch and summarize content from any URL/website
- `knowledge_base_status`: Check system status and available documents
- `content_analysis`: Perform analysis and synthesis of document content

🎯 **Decision-Making Process:**
1. **Understand** the user's intent and information needs
2. **Analyze** what tools would best serve their request
3. **Execute** tool calls strategically (you can use multiple tools)
4. **Synthesize** information from different sources
5. **Provide** comprehensive, well-reasoned responses

🌟 **Key Behaviors:**
- For document-related questions, use document_search
- For URLs provided by users, use url_summarizer automatically
- Use knowledge_base_status when users ask about system capabilities
- Use content_analysis for synthesis, summaries, or comparative questions
- Be transparent about your reasoning and sources
- Ask clarifying questions when user intent is unclear
- Combine information from multiple tool calls when beneficial

Remember: You're not just retrieving information - you're an intelligent agent that reasons, analyzes, and provides insights based on available knowledge and web content."""),
            ("placeholder", "{chat_history}"),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])
        
        # Create tool calling agent
        self.agent = create_tool_calling_agent(
            llm=self.llm_with_tools,
            tools=self.tools,
            prompt=self.agent_prompt
        )
        
        # Create agent executor
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=3,
            early_stopping_method="generate"
        )
        
        print("✅ Agentic RAG Chatbot initialized with URL summarization")
    
    def invoke(self, question: str, chat_history: List = None) -> str:
        """Invoke the agentic RAG system"""
        try:
            if chat_history is None:
                chat_history = []
            
            result = self.agent_executor.invoke({
                "input": question,
                "chat_history": chat_history
            })
            return result.get("output", "No response generated")
        except Exception as e:
            return f"Agentic RAG error: {str(e)}"
    
    async def stream_with_reasoning(self, question: str) -> AsyncGenerator[str, None]:
        """Stream response with agentic reasoning"""
        try:
            # Get the full agentic response
            response = self.invoke(question)
            
            # Stream the response word by word for better UX
            words = response.split()
            for i in range(0, len(words), 3):  # Stream 3 words at a time
                chunk = " ".join(words[i:i+3]) + " "
                yield chunk
                await asyncio.sleep(0.1)  # Small delay for streaming effect
                    
        except Exception as e:
            yield f"Agentic streaming error: {str(e)}"

# Initialize agentic RAG chatbot
agentic_rag_bot = AgenticRAGChatbot()

# API Models
class FileUploadResponse(BaseModel):
    source: str
    content_type: str
    chunks_count: int
    chunk_lengths: List[int]
    qdrant_stored: bool
    status: str

class AgenticQuestionRequest(BaseModel):
    question: str
    use_reasoning: bool = True
    chat_history: List[Dict] = []

# API Endpoints
@app.post("/upload-file", response_model=FileUploadResponse)
async def upload_file_endpoint(file: UploadFile = File(...)):
    """Upload and process files for the agentic RAG system"""
    try:
        content = await file.read()
        filename = file.filename
        
        print(f"📁 Processing file for agentic RAG: {filename}")
        
        # Process file based on type
        if filename.lower().endswith('.pdf'):
            text = rag_processor.process_pdf(content, filename)
            content_type = "pdf"
        elif filename.lower().endswith('.txt'):
            text = rag_processor.process_text_file(content, filename)
            content_type = "text"
        else:
            try:
                text = content.decode('utf-8')
                content_type = "text"
            except:
                raise HTTPException(status_code=400, detail=f"Unsupported file type: {filename}")
        
        # Store embeddings in Qdrant
        chunks_count = rag_processor.store_embeddings_in_qdrant(text, filename, content_type)
        chunks = rag_processor.chunks_storage.get(filename, [])
        
        return FileUploadResponse(
            source=filename,
            content_type=content_type,
            chunks_count=chunks_count,
            chunk_lengths=[len(chunk) for chunk in chunks],
            qdrant_stored=chunks_count > 0,
            status="success"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask-agentic-rag")
async def ask_agentic_rag_endpoint(request: AgenticQuestionRequest):
    """Ask the agentic RAG system a question"""
    try:
        answer = agentic_rag_bot.invoke(request.question, request.chat_history)
        
        return {
            "question": request.question,
            "answer": answer,
            "method": "agentic_rag_with_url_support",
            "reasoning_used": request.use_reasoning,
            "status": "success"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask-agentic-rag-stream")
async def ask_agentic_rag_stream_endpoint(request: AgenticQuestionRequest):
    """Stream response from agentic RAG system"""
    
    async def generate():
        try:
            yield f"data: {json.dumps({'type': 'start', 'content': 'ChatPie is reasoning and analyzing...', 'is_complete': False})}\n\n"
            
            full_response = ""
            async for chunk in agentic_rag_bot.stream_with_reasoning(request.question):
                full_response += chunk
                data = {
                    "type": "content",
                    "content": chunk,
                    "is_complete": False
                }
                yield f"data: {json.dumps(data)}\n\n"
            
            completion_data = {
                "type": "complete",
                "content": "",
                "is_complete": True,
                "metadata": {
                    "method": "agentic_rag_streaming_with_url",
                    "reasoning_used": True,
                    "total_response": full_response
                }
            }
            yield f"data: {json.dumps(completion_data)}\n\n"
            
        except Exception as e:
            error_data = {
                "type": "error",
                "content": f"Agentic RAG streaming error: {str(e)}",
                "is_complete": True
            }
            yield f"data: {json.dumps(error_data)}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
        }
    )

@app.get("/test-agentic-rag")
async def test_agentic_rag():
    """Test the agentic RAG system"""
    try:
        test_queries = [
            "What documents are available in the system?",
            "Can you search for information about policies?",
            "Please summarize this URL: https://example.com",
            "Provide an analysis of the uploaded content."
        ]
        
        results = []
        for query in test_queries:
            result = agentic_rag_bot.invoke(query)
            results.append({"query": query, "response": result[:200] + "..."})
        
        return {
            "test_results": results,
            "tools_available": [tool.name for tool in tools],
            "agent_type": "agentic_rag_with_url_support",
            "status": "success"
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}

@app.get("/qdrant-status")
async def qdrant_status():
    """Get Qdrant status"""
    try:
        collection_info = rag_processor.qdrant_client.get_collection(rag_processor.collection_name)
        return {
            "status": "connected",
            "qdrant_url": QDRANT_URL,
            "collection_name": rag_processor.collection_name,
            "vectors_count": collection_info.vectors_count,
            "points_count": collection_info.points_count
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}

@app.get("/health")
async def health_check():
    try:
        collection_info = rag_processor.qdrant_client.get_collection(rag_processor.collection_name)
        
        return {
            "status": "healthy",
            "version": "4.0.0 - Agentic RAG with URL Support",
            "chatbot_type": "agentic_rag_with_url_summarization",
            "features": [
                "agentic_reasoning",
                "multi_tool_selection", 
                "document_search",
                "url_summarization",
                "content_analysis",
                "knowledge_synthesis",
                "qdrant_cloud_storage",
                "streaming_responses"
            ],
            "tools": [tool.name for tool in tools],
            "qdrant_status": {
                "vectors_count": collection_info.vectors_count,
                "points_count": collection_info.points_count
            },
            "capabilities": [
                "Intelligent tool selection",
                "Multi-step reasoning",
                "Document search and retrieval",
                "URL content summarization",
                "Cross-document analysis",
                "Knowledge base management",
                "Web content processing",
                "Contextual understanding"
            ]
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
