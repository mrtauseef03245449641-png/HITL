"""
PostgreSQL Database Manager with pgvector for vector storage
Handles course documents, embeddings, and session data
"""
import os
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import uuid

# Try to import psycopg2, if not available use fallback
try:
    import psycopg2
    from psycopg2 import sql
    POSTGRES_AVAILABLE = True
except ImportError:
    POSTGRES_AVAILABLE = False
    print("Warning: psycopg2 not available, using in-memory fallback")


@dataclass
class DatabaseConfig:
    """PostgreSQL database configuration"""
    host: str = os.getenv("DB_HOST", "localhost")
    port: int = int(os.getenv("DB_PORT", "5432"))
    database: str = os.getenv("DB_NAME", "ragchatbot")
    user: str = os.getenv("DB_USER", "postgres")
    password: str = os.getenv("DB_PASSWORD", "postgres")
    use_pgvector: bool = os.getenv("USE_PGVECTOR", "true").lower() == "true"


class PostgreSQLManager:
    """Manages PostgreSQL database with pgvector for vector storage"""

    def __init__(self, config: DatabaseConfig):
        self.config = config
        self.conn = None

        if not POSTGRES_AVAILABLE:
            self.use_fallback = True
            self._init_fallback()
            return

        self.use_fallback = False
        self._init_database()

    def _init_fallback(self):
        """Initialize in-memory fallback storage"""
        self.courses = {}
        self.documents = {}
        self.sessions = {}
        self.qa_reports = {}
        self.course_counter = 0
        self.doc_counter = 0
        print("Using in-memory fallback storage")

    def _init_database(self):
        """Initialize PostgreSQL database and tables"""
        try:
            # Connect to default postgres database first
            self.conn = psycopg2.connect(
                host=self.config.host,
                port=self.config.port,
                database="postgres",
                user=self.config.user,
                password=self.config.password
            )
            self.conn.autocommit = True

            # Create database if not exists
            with self.conn.cursor() as cur:
                cur.execute("SELECT 1 FROM pg_database WHERE datname = %s",
                           (self.config.database,))
                if not cur.fetchone():
                    cur.execute(sql.SQL("CREATE DATABASE {}").format(
                        sql.Identifier(self.config.database)))
                    print(f"Created database: {self.config.database}")

            self.conn.close()

            # Connect to the app database
            self.conn = psycopg2.connect(
                host=self.config.host,
                port=self.config.port,
                database=self.config.database,
                user=self.config.user,
                password=self.config.password
            )

            # Enable pgvector extension
            with self.conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")

            # Create tables
            self._create_tables()
            print("PostgreSQL database initialized with pgvector")

        except Exception as e:
            print(f"Error initializing PostgreSQL: {e}")
            print("Falling back to in-memory storage")
            self.use_fallback = True
            self._init_fallback()

    def _create_tables(self):
        """Create necessary database tables"""
        with self.conn.cursor() as cur:
            # Courses table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS courses (
                    id SERIAL PRIMARY KEY,
                    course_id VARCHAR(255) UNIQUE NOT NULL,
                    title VARCHAR(500) NOT NULL,
                    link TEXT,
                    instructor VARCHAR(255),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Documents/Chunks table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id SERIAL PRIMARY KEY,
                    doc_id VARCHAR(255) UNIQUE NOT NULL,
                    course_id VARCHAR(255) REFERENCES courses(course_id),
                    lesson_number INTEGER,
                    lesson_title VARCHAR(500),
                    content TEXT NOT NULL,
                    embedding VECTOR(384),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Sessions table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id VARCHAR(255) PRIMARY KEY,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_active TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Conversation history table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id SERIAL PRIMARY KEY,
                    session_id VARCHAR(255) REFERENCES sessions(session_id),
                    role VARCHAR(50) NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # QA Reports table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS qa_reports (
                    response_id VARCHAR(255) PRIMARY KEY,
                    query TEXT NOT NULL,
                    response TEXT,
                    confidence_level VARCHAR(50),
                    confidence_score FLOAT,
                    sources JSONB,
                    hitl_status VARCHAR(50) DEFAULT 'pending',
                    human_feedback TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Create indexes
            cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_course ON document_chunks(course_id)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_sessions_active ON sessions(last_active)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_qa_reports_status ON qa_reports(hitl_status)")

            self.conn.commit()

    # Course Operations
    def add_course(self, course_id: str, title: str, link: str = "", instructor: str = "") -> bool:
        """Add a new course to the database"""
        if self.use_fallback:
            self.course_counter += 1
            self.courses[course_id] = {
                "id": self.course_counter,
                "course_id": course_id,
                "title": title,
                "link": link,
                "instructor": instructor,
                "created_at": datetime.now().isoformat()
            }
            return True

        try:
            with self.conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO courses (course_id, title, link, instructor)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (course_id) DO NOTHING
                """, (course_id, title, link, instructor))
                self.conn.commit()
                return True
        except Exception as e:
            print(f"Error adding course: {e}")
            return False

    def get_courses(self) -> List[Dict]:
        """Get all courses"""
        if self.use_fallback:
            return list(self.courses.values())

        try:
            with self.conn.cursor() as cur:
                cur.execute("SELECT course_id, title, link, instructor, created_at FROM courses ORDER BY created_at DESC")
                return [dict(zip(['course_id', 'title', 'link', 'instructor', 'created_at'], row)) for row in cur.fetchall()]
        except Exception as e:
            print(f"Error getting courses: {e}")
            return []

    def get_course_count(self) -> int:
        """Get total number of courses"""
        if self.use_fallback:
            return len(self.courses)

        try:
            with self.conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM courses")
                return cur.fetchone()[0]
        except Exception:
            return 0

    # Document Operations
    def add_document_chunk(self, doc_id: str, course_id: str, lesson_number: int,
                          lesson_title: str, content: str, embedding: Optional[List[float]] = None) -> bool:
        """Add a document chunk to the database"""
        if self.use_fallback:
            self.doc_counter += 1
            self.documents[doc_id] = {
                "doc_id": doc_id,
                "course_id": course_id,
                "lesson_number": lesson_number,
                "lesson_title": lesson_title,
                "content": content,
                "embedding": embedding
            }
            return True

        try:
            with self.conn.cursor() as cur:
                # Convert embedding to string if present
                emb_str = None
                if embedding:
                    emb_str = "[" + ",".join(map(str, embedding)) + "]"

                cur.execute("""
                    INSERT INTO document_chunks (doc_id, course_id, lesson_number, lesson_title, content, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (doc_id) DO NOTHING
                """, (doc_id, course_id, lesson_number, lesson_title, content, emb_str))
                self.conn.commit()
                return True
        except Exception as e:
            print(f"Error adding document chunk: {e}")
            return False

    def search_chunks(self, query: str, course_filter: str = None, limit: int = 5) -> List[Dict]:
        """Search document chunks (simple text search if no vector)"""
        if self.use_fallback:
            results = []
            query_lower = query.lower()
            for doc in self.documents.values():
                if course_filter and doc['course_id'] != course_filter:
                    continue
                if query_lower in doc['content'].lower():
                    results.append({
                        "content": doc['content'],
                        "course_id": doc['course_id'],
                        "lesson_number": doc['lesson_number']
                    })
            return results[:limit]

        try:
            with self.conn.cursor() as cur:
                if course_filter:
                    cur.execute("""
                        SELECT content, course_id, lesson_number, lesson_title
                        FROM document_chunks
                        WHERE course_id = %s AND content ILIKE %s
                        LIMIT %s
                    """, (course_filter, f"%{query}%", limit))
                else:
                    cur.execute("""
                        SELECT content, course_id, lesson_number, lesson_title
                        FROM document_chunks
                        WHERE content ILIKE %s
                        LIMIT %s
                    """, (f"%{query}%", limit))

                return [dict(zip(['content', 'course_id', 'lesson_number', 'lesson_title'], row))
                        for row in cur.fetchall()]
        except Exception as e:
            print(f"Error searching chunks: {e}")
            return []

    def clear_documents(self, course_id: str = None):
        """Clear documents from database"""
        if self.use_fallback:
            if course_id:
                self.documents = {k: v for k, v in self.documents.items() if v['course_id'] != course_id}
            else:
                self.documents = {}
            return

        try:
            with self.conn.cursor() as cur:
                if course_id:
                    cur.execute("DELETE FROM document_chunks WHERE course_id = %s", (course_id,))
                else:
                    cur.execute("DELETE FROM document_chunks")
                self.conn.commit()
        except Exception as e:
            print(f"Error clearing documents: {e}")

    # Session Operations
    def create_session(self, session_id: str = None) -> str:
        """Create a new session"""
        if not session_id:
            session_id = str(uuid.uuid4())

        if self.use_fallback:
            self.sessions[session_id] = {
                "session_id": session_id,
                "created_at": datetime.now().isoformat(),
                "last_active": datetime.now().isoformat()
            }
            return session_id

        try:
            with self.conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO sessions (session_id) VALUES (%s)
                    ON CONFLICT (session_id) DO NOTHING
                """, (session_id,))
                self.conn.commit()
            return session_id
        except Exception as e:
            print(f"Error creating session: {e}")
            return session_id

    def add_conversation(self, session_id: str, role: str, content: str):
        """Add conversation message to session"""
        if self.use_fallback:
            if session_id not in self.sessions:
                self.sessions[session_id] = {"session_id": session_id}
            return

        try:
            with self.conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO conversation_history (session_id, role, content)
                    VALUES (%s, %s, %s)
                """, (session_id, role, content))
                cur.execute("UPDATE sessions SET last_active = CURRENT_TIMESTAMP WHERE session_id = %s",
                           (session_id,))
                self.conn.commit()
        except Exception as e:
            print(f"Error adding conversation: {e}")

    def get_conversation_history(self, session_id: str, limit: int = 10) -> List[Dict]:
        """Get conversation history for a session"""
        if self.use_fallback:
            return []

        try:
            with self.conn.cursor() as cur:
                cur.execute("""
                    SELECT role, content FROM conversation_history
                    WHERE session_id = %s
                    ORDER BY created_at DESC LIMIT %s
                """, (session_id, limit))
                return [dict(zip(['role', 'content'], row)) for row in cur.fetchall()]
        except Exception as e:
            print(f"Error getting conversation: {e}")
            return []

    # QA Report Operations
    def save_qa_report(self, response_id: str, query: str, response: str,
                      confidence_level: str, confidence_score: float,
                      sources: List[str], hitl_status: str = "pending"):
        """Save QA report"""
        if self.use_fallback:
            self.qa_reports[response_id] = {
                "response_id": response_id,
                "query": query,
                "response": response,
                "confidence_level": confidence_level,
                "confidence_score": confidence_score,
                "sources": sources,
                "hitl_status": hitl_status
            }
            return

        try:
            with self.conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO qa_reports (response_id, query, response, confidence_level, confidence_score, sources, hitl_status)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (response_id) DO UPDATE SET
                        hitl_status = EXCLUDED.hitl_status,
                        human_feedback = EXCLUDED.human_feedback
                """, (response_id, query, response, confidence_level, confidence_score,
                      json.dumps(sources), hitl_status))
                self.conn.commit()
        except Exception as e:
            print(f"Error saving QA report: {e}")

    def update_qa_feedback(self, response_id: str, approved: bool, feedback: str = None):
        """Update QA report with human feedback"""
        status = "approved" if approved else "rejected"

        if self.use_fallback:
            if response_id in self.qa_reports:
                self.qa_reports[response_id]["hitl_status"] = status
                self.qa_reports[response_id]["human_feedback"] = feedback
            return

        try:
            with self.conn.cursor() as cur:
                cur.execute("""
                    UPDATE qa_reports
                    SET hitl_status = %s, human_feedback = %s
                    WHERE response_id = %s
                """, (status, feedback, response_id))
                self.conn.commit()
        except Exception as e:
            print(f"Error updating QA feedback: {e}")

    def get_pending_qa_reports(self) -> List[Dict]:
        """Get all pending QA reports"""
        if self.use_fallback:
            return [r for r in self.qa_reports.values() if r["hitl_status"] == "pending"]

        try:
            with self.conn.cursor() as cur:
                cur.execute("""
                    SELECT response_id, query, response, confidence_level, confidence_score, sources
                    FROM qa_reports
                    WHERE hitl_status = 'pending'
                    ORDER BY created_at DESC
                """)
                return [dict(zip(['response_id', 'query', 'response', 'confidence_level', 'confidence_score', 'sources'], row))
                        for row in cur.fetchall()]
        except Exception as e:
            print(f"Error getting pending QA reports: {e}")
            return []

    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()


# Global database instance
_db_manager = None

def get_database(config: DatabaseConfig = None) -> PostgreSQLManager:
    """Get the global database manager instance"""
    global _db_manager
    if _db_manager is None:
        if config is None:
            config = DatabaseConfig()
        _db_manager = PostgreSQLManager(config)
    return _db_manager