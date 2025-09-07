import streamlit as st
import requests
import json
from typing import Dict, List
from datetime import datetime

# Configuration
BACKEND_URL = "http://localhost:8000"

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

if "use_streaming" not in st.session_state:
    st.session_state.use_streaming = True

def upload_file_to_backend(uploaded_file):
    """Upload file to agentic RAG backend"""
    try:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        
        with st.spinner(f"🧠 Processing {uploaded_file.name} for Agentic RAG..."):
            response = requests.post(f"{BACKEND_URL}/upload-file", files=files, timeout=300)
            
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Upload failed: {response.text}")
            return None
    except Exception as e:
        st.error(f"Upload error: {e}")
        return None

def ask_agentic_rag(question: str, chat_history: List = None):
    """Ask agentic RAG system"""
    try:
        payload = {
            "question": question,
            "use_reasoning": True,
            "chat_history": chat_history or []
        }
        
        with st.spinner("🧠 ChatPie is reasoning and searching..."):
            response = requests.post(
                f"{BACKEND_URL}/ask-agentic-rag",
                json=payload,
                timeout=120
            )
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Agentic RAG failed: {response.text}")
            return None
    except Exception as e:
        st.error(f"Agentic RAG error: {e}")
        return None

def stream_agentic_rag_response(question: str, chat_history: List = None):
    """Stream agentic RAG response"""
    try:
        url = f"{BACKEND_URL}/ask-agentic-rag-stream"
        payload = {
            "question": question,
            "use_reasoning": True,
            "chat_history": chat_history or []
        }
        
        headers = {
            'Accept': 'text/event-stream',
            'Cache-Control': 'no-cache'
        }
        
        response = requests.post(url, json=payload, headers=headers, stream=True)
        
        if response.status_code == 200:
            for line in response.iter_lines():
                if line:
                    line_str = line.decode('utf-8')
                    if line_str.startswith('data: '):
                        try:
                            data = json.loads(line_str[6:])
                            yield data
                        except json.JSONDecodeError:
                            continue
        else:
            yield {"type": "error", "content": f"HTTP {response.status_code}: {response.text}", "is_complete": True}
            
    except Exception as e:
        yield {"type": "error", "content": f"Error: {str(e)}", "is_complete": True}

def main():
    st.set_page_config(
        page_title="ChatPie - Agentic RAG Chatbot",
        page_icon="🥧🧠",
        layout="wide"
    )
    
    st.title("🥧🧠 ChatPie - Agentic RAG Chatbot")
    st.markdown("*Intelligent reasoning with retrieval-augmented generation*")
    
    # Sidebar
    with st.sidebar:
        st.header("🎛️ Agentic Control Panel")
        
        # System Info
        st.subheader("🧠 System Capabilities")
        st.markdown("""
        **🔍 Intelligent Tools:**
        - Document Search & Retrieval
        - Knowledge Base Analysis  
        - Content Synthesis
        - Multi-step Reasoning
        
        **🎯 Agentic Features:**
        - Dynamic tool selection
        - Context-aware responses
        - Cross-document analysis
        - Reasoning transparency
        """)
        
        st.markdown("---")
        
        # Settings
        st.subheader("⚙️ Chat Settings")
        
        st.session_state.use_streaming = st.checkbox(
            "Enable Streaming",
            value=st.session_state.use_streaming,
            help="Stream responses with real-time reasoning"
        )
        
        st.markdown("---")
        
        # Test Agentic RAG
        st.subheader("🧪 Test Agentic System")
        if st.button("Test Agentic RAG"):
            with st.spinner("Testing agentic capabilities..."):
                try:
                    response = requests.get(f"{BACKEND_URL}/test-agentic-rag")
                    if response.status_code == 200:
                        result = response.json()
                        st.success("✅ Agentic RAG working!")
                        with st.expander("Test Results"):
                            for test_result in result["test_results"]:
                                st.write(f"**Q:** {test_result['query']}")
                                st.write(f"**A:** {test_result['response']}")
                                st.write("---")
                    else:
                        st.error("❌ Test failed")
                except Exception as e:
                    st.error(f"Test error: {e}")
        
        st.markdown("---")
        
        # Knowledge Base Status
        st.subheader("📚 Knowledge Base")
        try:
            response = requests.get(f"{BACKEND_URL}/qdrant-status", timeout=5)
            if response.status_code == 200:
                status = response.json()
                st.success("✅ Qdrant Connected")
                st.metric("Vectors", status.get("vectors_count", 0))
                st.metric("Documents", len(st.session_state.uploaded_files))
            else:
                st.error("❌ Connection failed")
        except:
            st.error("❌ Cannot connect")
        
        st.markdown("---")
        
        # Example Questions
        st.subheader("💡 Example Questions")
        example_questions = [
            "What documents are in the knowledge base?",
            "Can you search for information about policies?",
            "Analyze the main themes in the uploaded content",
            "Compare information across different documents",
            "Summarize the key findings from all documents"
        ]
        
        for question in example_questions:
            if st.button(question, key=f"example_{hash(question)}"):
                # Add to chat
                st.session_state.messages.append({
                    "role": "user",
                    "content": question,
                    "timestamp": datetime.now().strftime("%H:%M")
                })
                st.rerun()
    
    # File Upload Section
    st.subheader("📁 Upload Documents for Agentic Analysis")
    
    uploaded_files = st.file_uploader(
        "Upload documents for the agentic RAG system",
        type=['pdf', 'txt'],
        accept_multiple_files=True,
        help="Upload documents that the agentic system can reason about and analyze"
    )
    
    if uploaded_files:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.write(f"📤 Ready to process {len(uploaded_files)} file(s) for agentic RAG")
            for uploaded_file in uploaded_files:
                st.write(f"📄 {uploaded_file.name}")
        
        with col2:
            if st.button("🧠 Process for Agentic RAG"):
                success_count = 0
                for uploaded_file in uploaded_files:
                    result = upload_file_to_backend(uploaded_file)
                    if result:
                        st.session_state.uploaded_files.append(result)
                        success_count += 1
                        st.success(f"🧠 {result['source']} processed!")
                        st.info(f"Created {result['chunks_count']} searchable chunks")
                
                if success_count > 0:
                    st.balloons()
                    st.success(f"🎉 Agentic RAG system loaded {success_count} documents!")
    
    # Display processed files
    if st.session_state.uploaded_files:
        st.subheader("📋 Agentic Knowledge Base")
        total_chunks = sum(file_data['chunks_count'] for file_data in st.session_state.uploaded_files)
        st.info(f"🧠 **Agentic Analysis Ready** - {len(st.session_state.uploaded_files)} documents, {total_chunks} chunks available for reasoning")
        
        for file_data in st.session_state.uploaded_files:
            with st.expander(f"📁 {file_data['source']} - {file_data['chunks_count']} chunks"):
                col1, col2 = st.columns([2, 2])
                with col1:
                    st.write(f"**Type:** {file_data['content_type']}")
                    st.write(f"**Chunks:** {file_data['chunks_count']}")
                with col2:
                    if file_data.get('qdrant_stored'):
                        st.write("🧠 **Available for:** Agentic reasoning")
                        st.write("🔍 **Searchable:** Yes")
    
    # Chat Interface
    st.subheader("💬 Chat with Agentic RAG System")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            col1, col2 = st.columns([5, 1])
            with col1:
                st.markdown(message["content"])
                if message.get("method") == "agentic_rag":
                    st.caption("🧠 Agentic reasoning with tool selection")
                elif message.get("method") and "streaming" in message["method"]:
                    st.caption("⚡ Streamed agentic response")
            with col2:
                st.caption(message.get("timestamp", ""))
    
    # Chat input
    if prompt := st.chat_input("Ask me to reason about your documents..."):
        current_time = datetime.now().strftime("%H:%M")
        
        # Add user message
        user_message = {
            "role": "user",
            "content": prompt,
            "timestamp": current_time
        }
        st.session_state.messages.append(user_message)
        
        # Display user message
        with st.chat_message("user"):
            col1, col2 = st.columns([5, 1])
            with col1:
                st.markdown(prompt)
            with col2:
                st.caption(current_time)
        
        # Get agentic RAG response
        with st.chat_message("assistant"):
            if st.session_state.use_streaming:
                # Streaming agentic response
                response_placeholder = st.empty()
                full_response = ""
                method = ""
                
                for chunk in stream_agentic_rag_response(prompt, st.session_state.messages[:-1]):
                    if chunk["type"] == "content":
                        full_response += chunk["content"]
                        response_placeholder.markdown(full_response + "▌")
                    elif chunk["type"] == "complete":
                        method = chunk.get("metadata", {}).get("method", "agentic_rag_streaming")
                        response_placeholder.markdown(full_response)
                        break
                    elif chunk["type"] == "error":
                        response_placeholder.error(chunk["content"])
                        full_response = chunk["content"]
                        method = "error"
                        break
                
            else:
                # Non-streaming agentic response
                response_data = ask_agentic_rag(prompt, st.session_state.messages[:-1])
                
                if response_data:
                    full_response = response_data["answer"]
                    method = response_data.get("method", "agentic_rag")
                    
                    st.markdown(full_response)
                else:
                    st.error("❌ Agentic RAG system failed")
                    full_response = "Error: Agentic RAG system failed"
                    method = "error"
            
            # Show method indicator
            if method and method != "error":
                if "agentic" in method:
                    st.caption("🧠 Agentic reasoning completed")
                elif "streaming" in method:
                    st.caption("⚡ Streamed with agentic reasoning")
            
            # Add assistant message to history
            if 'full_response' in locals():
                assistant_message = {
                    "role": "assistant",
                    "content": full_response,
                    "timestamp": datetime.now().strftime("%H:%M"),
                    "method": method
                }
                st.session_state.messages.append(assistant_message)

if __name__ == "__main__":
    main()
