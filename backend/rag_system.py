from typing import List, Tuple, Optional, Dict
import os
from document_processor import DocumentProcessor
from vector_store import VectorStore
from ai_generator import AIGenerator
from session_manager import SessionManager
from search_tools import ToolManager, CourseSearchTool
from web_search_tools import DuckDuckGoSearchTool, WikipediaSearchTool, HybridSearchTool
from qa_protocols import QAProtocol, ConfidenceLevel, SourceType
from multi_agent import MultiAgentSystem
from database import get_database, DatabaseConfig
from models import Course, Lesson, CourseChunk


class RAGSystem:
    """Main orchestrator for the Retrieval-Augmented Generation system with Agentic Search and QA"""

    def __init__(self, config):
        self.config = config

        # Initialize core components
        self.document_processor = DocumentProcessor(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        self.vector_store = VectorStore(config.FAISS_PATH, config.EMBEDDING_MODEL, config.MAX_RESULTS)
        self.ai_generator = AIGenerator(config.OLLAMA_HOST, config.OLLAMA_MODEL)
        self.session_manager = SessionManager(config.MAX_HISTORY)

        # Initialize Database (PostgreSQL or in-memory fallback)
        db_config = DatabaseConfig(
            host=config.DB_HOST,
            port=config.DB_PORT,
            database=config.DB_NAME,
            user=config.DB_USER,
            password=config.DB_PASSWORD,
            use_pgvector=config.USE_PGVECTOR
        )
        self.db = get_database(db_config)

        # Initialize QA Protocol
        self.qa_protocol = QAProtocol()

        # Initialize course search tool
        self.tool_manager = ToolManager()
        self.search_tool = CourseSearchTool(self.vector_store)
        self.tool_manager.register_tool(self.search_tool)

        # Initialize web search tools (DuckDuckGo + Wikipedia)
        self.web_search_tool = HybridSearchTool()
        self.tool_manager.register_tool(self.web_search_tool)

        # Initialize Multi-Agent System
        self.multi_agent = MultiAgentSystem(config)
        self.multi_agent.set_vector_store(self.vector_store)
    
    def add_course_document(self, file_path: str) -> Tuple[Course, int]:
        """
        Add a single course document to the knowledge base.
        
        Args:
            file_path: Path to the course document
            
        Returns:
            Tuple of (Course object, number of chunks created)
        """
        try:
            # Process the document
            course, course_chunks = self.document_processor.process_course_document(file_path)
            
            # Add course metadata to vector store for semantic search
            self.vector_store.add_course_metadata(course)
            
            # Add course content chunks to vector store
            self.vector_store.add_course_content(course_chunks)
            
            return course, len(course_chunks)
        except Exception as e:
            print(f"Error processing course document {file_path}: {e}")
            return None, 0
    
    def add_course_folder(self, folder_path: str, clear_existing: bool = False) -> Tuple[int, int]:
        """
        Add all course documents from a folder.
        
        Args:
            folder_path: Path to folder containing course documents
            clear_existing: Whether to clear existing data first
            
        Returns:
            Tuple of (total courses added, total chunks created)
        """
        total_courses = 0
        total_chunks = 0
        
        # Clear existing data if requested
        if clear_existing:
            print("Clearing existing data for fresh rebuild...")
            self.vector_store.clear_all_data()
        
        if not os.path.exists(folder_path):
            print(f"Folder {folder_path} does not exist")
            return 0, 0
        
        # Get existing course titles to avoid re-processing
        existing_course_titles = set(self.vector_store.get_existing_course_titles())
        
        # Process each file in the folder
        for file_name in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file_name)
            if os.path.isfile(file_path) and file_name.lower().endswith(('.pdf', '.docx', '.txt')):
                try:
                    # Check if this course might already exist
                    # We'll process the document to get the course ID, but only add if new
                    course, course_chunks = self.document_processor.process_course_document(file_path)
                    
                    if course and course.title not in existing_course_titles:
                        # This is a new course - add it to the vector store
                        self.vector_store.add_course_metadata(course)
                        self.vector_store.add_course_content(course_chunks)
                        total_courses += 1
                        total_chunks += len(course_chunks)
                        print(f"Added new course: {course.title} ({len(course_chunks)} chunks)")
                        existing_course_titles.add(course.title)
                    elif course:
                        print(f"Course already exists: {course.title} - skipping")
                except Exception as e:
                    print(f"Error processing {file_name}: {e}")
        
        return total_courses, total_chunks
    
    def query(self, query: str, session_id: Optional[str] = None) -> Tuple[str, List[str], Dict]:
        """
        Process a user query using the RAG system with agentic search and QA protocols.

        Args:
            query: User's question
            session_id: Optional session ID for conversation context

        Returns:
            Tuple of (response, sources list, qa_report dict)
        """
        # Create prompt for the AI with clear instructions
        prompt = f"""Answer this question. Use course search for course-related questions,
and web search (DuckDuckGo + Wikipedia) for general knowledge questions: {query}"""

        # Get conversation history if session exists
        history = None
        if session_id:
            history = self.session_manager.get_conversation_history(session_id)

        # Generate response using AI with tools
        response = self.ai_generator.generate_response(
            query=prompt,
            conversation_history=history,
            tools=self.tool_manager.get_tool_definitions(),
            tool_manager=self.tool_manager
        )

        # Get sources from the search tool
        sources = self.tool_manager.get_last_sources()

        # Reset sources after retrieving them
        self.tool_manager.reset_sources()

        # Generate QA report
        response_id = self.qa_protocol.generate_response_id(query)

        # Determine source types for confidence calculation
        has_course = any("lesson" in s.lower() or "course" in s.lower() for s in sources)
        has_web = any("wiki" in s.lower() or "duckduckgo" in s.lower() for s in sources)

        from qa_protocols import ConfidenceScorer
        confidence_level, confidence_score = ConfidenceScorer.calculate_confidence(
            response, sources, has_course, has_web
        )

        qa_report = self.qa_protocol.create_qa_report(
            response_id=response_id,
            response=response,
            sources=sources,
            confidence_level=confidence_level,
            confidence_score=confidence_score
        )

        # Update conversation history
        if session_id:
            self.session_manager.add_exchange(session_id, query, response)

        # Return response with sources and QA report
        return response, sources, self.qa_protocol.export_report(response_id)
    
    def get_course_analytics(self) -> Dict:
        """Get analytics about the course catalog"""
        return {
            "total_courses": self.vector_store.get_course_count(),
            "course_titles": self.vector_store.get_existing_course_titles()
        }