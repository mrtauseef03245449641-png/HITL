from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os
import json
import tempfile

from config import config
from rag_system import RAGSystem

# Custom static file handler with no-cache headers for development
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os
from pathlib import Path


import warnings
warnings.filterwarnings("ignore", message="resource_tracker: There appear to be.*")


# Initialize FastAPI app
app = FastAPI(title="RAG System", root_path="")

# Add trusted host middleware for proxy
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["*"]
)

# Enable CORS with proper settings for proxy
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# Initialize RAG system
rag_system = RAGSystem(config)

# Pydantic models for request/response
class QueryRequest(BaseModel):
    """Request model for course queries"""
    query: str
    session_id: Optional[str] = None

class QueryResponse(BaseModel):
    """Response model for course queries"""
    answer: str
    sources: List[str]
    session_id: str
    qa_report: Dict[str, Any]

class CourseStats(BaseModel):
    """Response model for course statistics"""
    total_courses: int
    course_titles: List[str]

class UploadResponse(BaseModel):
    """Response model for PDF upload"""
    success: bool
    message: str
    course_title: Optional[str] = None
    summary: Optional[str] = None

# PDF to text converter
def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from PDF file"""
    try:
        from pypdf import PdfReader
        text = ""
        reader = PdfReader(file_path)
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        raise Exception(f"Error extracting PDF: {str(e)}")

def convert_to_course_format(text: str, filename: str) -> dict:
    """Convert extracted text to course format with title and lessons"""
    lines = text.split('\n')
    title = filename.replace('.pdf', '').replace('_', ' ').title()

    # Try to detect lesson structure
    lessons = []
    current_lesson = None
    current_content = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Check for lesson markers
        if any(marker in line.lower() for marker in ['lesson', 'chapter', 'section', 'module']):
            # Save previous lesson
            if current_lesson:
                lessons.append({
                    'title': current_lesson,
                    'content': '\n'.join(current_content)
                })

            # Start new lesson
            current_lesson = line
            current_content = []
        else:
            if current_lesson:
                current_content.append(line)
            else:
                # Content before any lesson - add to title
                if not lessons:
                    title += " " + line[:50]

    # Save last lesson
    if current_lesson:
        lessons.append({
            'title': current_lesson,
            'content': '\n'.join(current_content)
        })

    # If no lessons detected, create a single lesson with all content
    if not lessons:
        lessons.append({
            'title': 'Main Content',
            'content': text
        })

    return {
        'title': title,
        'lessons': lessons
    }

def generate_summary(course_data: dict) -> str:
    """Generate a summary of the course using AI"""
    summary_parts = [f"Course: {course_data['title']}"]

    for i, lesson in enumerate(course_data['lessons'], 1):
        # Take first 200 chars of lesson content as preview
        preview = lesson['content'][:200].replace('\n', ' ')
        summary_parts.append(f"Lesson {i}: {lesson['title']} - {preview}...")

    return '\n\n'.join(summary_parts)

# API Endpoints

@app.post("/api/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Process a query and return response with sources and QA report"""
    try:
        # Create session if not provided
        session_id = request.session_id
        if not session_id:
            session_id = rag_system.session_manager.create_session()

        # Process query using RAG system (now returns 3 values)
        answer, sources, qa_report = rag_system.query(request.query, session_id)

        return QueryResponse(
            answer=answer,
            sources=sources,
            session_id=session_id,
            qa_report=qa_report
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/courses", response_model=CourseStats)
async def get_course_stats():
    """Get course analytics and statistics"""
    try:
        analytics = rag_system.get_course_analytics()
        return CourseStats(
            total_courses=analytics["total_courses"],
            course_titles=analytics["course_titles"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/sessions")
async def get_sessions():
    """Get all conversation sessions"""
    try:
        sessions = rag_system.session_manager.get_all_sessions()
        return {"sessions": sessions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/session/{session_id}")
async def get_session_history(session_id: str):
    """Get conversation history for a specific session"""
    try:
        messages = rag_system.session_manager.get_session_messages(session_id)
        return {"session_id": session_id, "messages": messages}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/upload-pdf", response_model=UploadResponse)
async def upload_pdf(
    file: UploadFile = File(...),
    course_title: str = Form(None),
    course_link: str = Form(""),
    instructor: str = Form("Unknown")
):
    """Upload a PDF file, convert to course format, and save to docs folder"""
    try:
        # Check if file is PDF
        if not file.filename.lower().endswith('.pdf'):
            return UploadResponse(
                success=False,
                message="Only PDF files are supported"
            )

        # Create temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = tmp_file.name

        try:
            # Extract text from PDF
            text = extract_text_from_pdf(tmp_path)

            if not text.strip():
                return UploadResponse(
                    success=False,
                    message="Could not extract text from PDF"
                )

            # Convert to course format
            filename = file.filename.replace('.pdf', '')
            course_data = convert_to_course_format(text, filename)

            # Override title if provided
            if course_title:
                course_data['title'] = course_title
            course_data['instructor'] = instructor
            course_data['course_link'] = course_link

            # Generate summary
            summary = generate_summary(course_data)

            # Save to docs folder in the required format
            course_file_path = os.path.join("../docs", f"{filename}.txt")
            with open(course_file_path, 'w', encoding='utf-8') as f:
                f.write(f"Course Title: {course_data['title']}\n")
                f.write(f"Course Link: {course_data['course_link']}\n")
                f.write(f"Course Instructor: {course_data['instructor']}\n\n")

                for lesson in course_data['lessons']:
                    f.write(f"Lesson {lesson.get('lesson_number', '')}: {lesson['title']}\n")
                    f.write(f"Lesson Link: \n")
                    f.write(f"{lesson['content']}\n\n")

            # Save summary to project_summary folder
            summary_dir = os.path.join("../project_summary")
            os.makedirs(summary_dir, exist_ok=True)
            summary_path = os.path.join(summary_dir, f"{filename}_summary.txt")
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write(summary)

            # Add to RAG system
            try:
                rag_system.vector_store.clear_all_data()
                courses, chunks = rag_system.add_course_folder("../docs", clear_existing=True)
                print(f"Indexed {courses} courses with {chunks} chunks")
            except Exception as e:
                print(f"Error re-indexing: {e}")

            return UploadResponse(
                success=True,
                message=f"Successfully uploaded and processed {file.filename}",
                course_title=course_data['title'],
                summary=summary
            )

        finally:
            # Clean up temp file
            os.unlink(tmp_path)

    except Exception as e:
        return UploadResponse(
            success=False,
            message=f"Error processing PDF: {str(e)}"
        )

@app.on_event("startup")
async def startup_event():
    """Load initial documents on startup"""
    docs_path = "../docs"
    if os.path.exists(docs_path):
        print("Loading initial documents...")
        try:
            courses, chunks = rag_system.add_course_folder(docs_path, clear_existing=False)
            print(f"Loaded {courses} courses with {chunks} chunks")
        except Exception as e:
            print(f"Error loading documents: {e}")


# Multi-Document Upload Endpoint
class MultiUploadResponse(BaseModel):
    """Response model for multi-document upload"""
    success: bool
    message: str
    uploaded_count: int
    failed_count: int
    courses: List[Dict[str, Any]]


@app.post("/api/upload-multiple", response_model=MultiUploadResponse)
async def upload_multiple_pdfs(
    files: List[UploadFile] = File(...),
    instructor: str = Form("Unknown")
):
    """Upload multiple PDF files at once"""
    uploaded_count = 0
    failed_count = 0
    courses = []

    for file in files:
        try:
            # Check if file is PDF
            if not file.filename.lower().endswith('.pdf'):
                failed_count += 1
                continue

            # Create temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                content = await file.read()
                tmp_file.write(content)
                tmp_path = tmp_file.name

            try:
                # Extract text from PDF
                text = extract_text_from_pdf(tmp_path)

                if not text.strip():
                    failed_count += 1
                    continue

                # Convert to course format
                filename = file.filename.replace('.pdf', '')
                course_data = convert_to_course_format(text, filename)
                course_data['instructor'] = instructor

                # Generate summary
                summary = generate_summary(course_data)

                # Save to docs folder
                course_file_path = os.path.join("../docs", f"{filename}.txt")
                with open(course_file_path, 'w', encoding='utf-8') as f:
                    f.write(f"Course Title: {course_data['title']}\n")
                    f.write(f"Course Link: \n")
                    f.write(f"Course Instructor: {course_data['instructor']}\n\n")

                    for i, lesson in enumerate(course_data['lessons']):
                        f.write(f"Lesson {i}: {lesson['title']}\n")
                        f.write(f"Lesson Link: \n")
                        f.write(f"{lesson['content']}\n\n")

                courses.append({
                    "filename": file.filename,
                    "title": course_data['title'],
                    "lessons": len(course_data['lessons'])
                })
                uploaded_count += 1

            finally:
                os.unlink(tmp_path)

        except Exception as e:
            print(f"Error processing {file.filename}: {e}")
            failed_count += 1

    # Re-index all documents
    if uploaded_count > 0:
        try:
            rag_system.vector_store.clear_all_data()
            courses_count, chunks_count = rag_system.add_course_folder("../docs", clear_existing=True)
            print(f"Indexed {courses_count} courses with {chunks_count} chunks")
        except Exception as e:
            print(f"Error re-indexing: {e}")

    return MultiUploadResponse(
        success=uploaded_count > 0,
        message=f"Uploaded {uploaded_count} files, {failed_count} failed",
        uploaded_count=uploaded_count,
        failed_count=failed_count,
        courses=courses
    )


# Multi-Agent Query Endpoint
@app.post("/api/agent-query", response_model=QueryResponse)
async def agent_query_documents(request: QueryRequest):
    """Process a query using the multi-agent system"""
    try:
        # Create session if not provided
        session_id = request.session_id
        if not session_id:
            session_id = rag_system.session_manager.create_session()

        # Get conversation history
        history = rag_system.session_manager.get_conversation_history(session_id)
        history_str = "\n".join([f"{m['role']}: {m['content']}" for m in history])

        # Get context from vector store
        context_results = rag_system.vector_store.search(request.query, limit=3)
        context = "\n\n".join(context_results.documents) if context_results.documents else ""

        # Process using multi-agent system
        result = rag_system.multi_agent.process_query(
            query=request.query,
            context=context,
            history=history_str
        )

        # Save to database
        if rag_system.db:
            rag_system.db.create_session(session_id)
            rag_system.db.add_conversation(session_id, "user", request.query)
            rag_system.db.add_conversation(session_id, "assistant", result["answer"])
            rag_system.db.save_qa_report(
                response_id=result["qa_report"]["response_id"],
                query=request.query,
                response=result["answer"],
                confidence_level=result["qa_report"]["confidence_level"],
                confidence_score=result["qa_report"]["confidence_score"],
                sources=result["sources"]
            )

        # Update session history
        rag_system.session_manager.add_exchange(session_id, request.query, result["answer"])

        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            session_id=session_id,
            qa_report=result["qa_report"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Database Sync Endpoint
@app.post("/api/db/sync")
async def sync_database():
    """Sync courses to database"""
    try:
        # Get courses from vector store
        courses = rag_system.vector_store.get_existing_course_titles()

        # Save to database
        for course_title in courses:
            course_id = course_title.lower().replace(" ", "_")
            rag_system.db.add_course(course_id, course_title)

        return {"success": True, "message": f"Synced {len(courses)} courses to database"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Agent Status Endpoint
@app.get("/api/agents/status")
async def get_agent_status():
    """Get status of all agents in the multi-agent system"""
    try:
        return {
            "coordinator_model": config.COORDINATOR_MODEL,
            "query_model": config.QUERY_MODEL,
            "qa_model": config.QA_MODEL,
            "search_model": config.SEARCH_MODEL,
            "database_type": "PostgreSQL" if not rag_system.db.use_fallback else "In-Memory",
            "active_agents": ["coordinator", "query_handler", "qa_checker", "web_searcher", "course_searcher"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# HITL (Human-in-the-Loop) QA Endpoints

class HITLFeedbackRequest(BaseModel):
    """Request model for HITL feedback"""
    response_id: str
    approved: bool
    feedback: Optional[str] = None


class HITLResponse(BaseModel):
    """Response model for HITL feedback"""
    success: bool
    message: str
    report: Dict[str, Any]


@app.post("/api/qa/feedback", response_model=HITLResponse)
async def submit_hitl_feedback(request: HITLFeedbackRequest):
    """Submit human feedback for a QA report (HITL workflow)"""
    try:
        report = rag_system.qa_protocol.process_hitl_feedback(
            response_id=request.response_id,
            approved=request.approved,
            feedback=request.feedback
        )

        return HITLResponse(
            success=True,
            message=f"Response {'approved' if request.approved else 'rejected'} successfully",
            report=rag_system.qa_protocol.export_report(request.response_id)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/qa/pending")
async def get_pending_qa_reviews():
    """Get all QA reports pending human review"""
    try:
        pending = rag_system.qa_protocol.get_pending_reviews()
        return {
            "pending_count": len(pending),
            "reports": [rag_system.qa_protocol.export_report(r.response_id) for r in pending]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/qa/report/{response_id}")
async def get_qa_report(response_id: str):
    """Get a specific QA report by ID"""
    try:
        report = rag_system.qa_protocol.get_report(response_id)
        if not report:
            raise HTTPException(status_code=404, detail="QA report not found")

        return rag_system.qa_protocol.export_report(response_id)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class DevStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if isinstance(response, FileResponse):
            # Add no-cache headers for development
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response
    
    
# Serve static files for the frontend
app.mount("/", StaticFiles(directory="../frontend", html=True), name="static")