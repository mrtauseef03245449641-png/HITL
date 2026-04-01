import os
import json
import pickle
import faiss
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from models import Course, CourseChunk
from sentence_transformers import SentenceTransformer


@dataclass
class SearchResults:
    """Container for search results with metadata"""
    documents: List[str]
    metadata: List[Dict[str, Any]]
    distances: List[float]
    error: Optional[str] = None

    @classmethod
    def from_faiss(cls, documents: List[str], metadata: List[Dict], distances: List[float]) -> 'SearchResults':
        """Create SearchResults from Faiss query results"""
        return cls(
            documents=documents,
            metadata=metadata,
            distances=distances
        )

    @classmethod
    def empty(cls, error_msg: str) -> 'SearchResults':
        """Create empty results with error message"""
        return cls(documents=[], metadata=[], distances=[], error=error_msg)

    def is_empty(self) -> bool:
        """Check if results are empty"""
        return len(self.documents) == 0


class VectorStore:
    """Vector storage using Faiss for course content and metadata"""

    def __init__(self, faiss_path: str, embedding_model: str, max_results: int = 5):
        self.max_results = max_results
        self.faiss_path = faiss_path

        # Initialize sentence transformer
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()

        # Create directory if it doesn't exist
        os.makedirs(faiss_path, exist_ok=True)

        # Initialize Faiss indexes
        self._init_indexes()

        # In-memory storage for metadata (mapped by index position)
        self.catalog_metadata: List[Dict] = []
        self.content_metadata: List[Dict] = []
        self.catalog_documents: List[str] = []
        self.content_documents: List[str] = []

        # Load existing data if available
        self._load_index()

    def _init_indexes(self):
        """Initialize Faiss indexes"""
        # Using IndexFlatIP (inner product) for cosine similarity
        # Note: embeddings will be normalized for cosine similarity
        self.catalog_index = faiss.IndexFlatIP(self.embedding_dim)
        self.content_index = faiss.IndexFlatIP(self.embedding_dim)

    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings for cosine similarity"""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
        return embeddings / norms

    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for a single text"""
        embedding = self.embedding_model.encode([text], convert_to_numpy=True)
        return self._normalize_embeddings(embedding)[0]

    def _get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Get embeddings for multiple texts"""
        embeddings = self.embedding_model.encode(texts, convert_to_numpy=True)
        return self._normalize_embeddings(embeddings)

    def _save_index(self):
        """Save Faiss indexes and metadata to disk"""
        # Save catalog index
        faiss.write_index(self.catalog_index, os.path.join(self.faiss_path, "catalog.index"))
        # Save content index
        faiss.write_index(self.content_index, os.path.join(self.faiss_path, "content.index"))

        # Save metadata
        metadata = {
            'catalog_documents': self.catalog_documents,
            'catalog_metadata': self.catalog_metadata,
            'content_documents': self.content_documents,
            'content_metadata': self.content_metadata
        }
        with open(os.path.join(self.faiss_path, "metadata.pkl"), 'wb') as f:
            pickle.dump(metadata, f)

    def _load_index(self):
        """Load Faiss indexes and metadata from disk"""
        catalog_path = os.path.join(self.faiss_path, "catalog.index")
        content_path = os.path.join(self.faiss_path, "content.index")
        metadata_path = os.path.join(self.faiss_path, "metadata.pkl")

        # Load catalog index
        if os.path.exists(catalog_path):
            self.catalog_index = faiss.read_index(catalog_path)

        # Load content index
        if os.path.exists(content_path):
            self.content_index = faiss.read_index(content_path)

        # Load metadata
        if os.path.exists(metadata_path):
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
                self.catalog_documents = metadata.get('catalog_documents', [])
                self.catalog_metadata = metadata.get('catalog_metadata', [])
                self.content_documents = metadata.get('content_documents', [])
                self.content_metadata = metadata.get('content_metadata', [])

    def search(self,
               query: str,
               course_name: Optional[str] = None,
               lesson_number: Optional[int] = None,
               limit: Optional[int] = None) -> SearchResults:
        """
        Main search interface that handles course resolution and content search.

        Args:
            query: What to search for in course content
            course_name: Optional course name/title to filter by
            lesson_number: Optional lesson number to filter by
            limit: Maximum results to return

        Returns:
            SearchResults object with documents and metadata
        """
        # Step 1: Resolve course name if provided
        course_title = None
        if course_name:
            course_title = self._resolve_course_name(course_name)
            if not course_title:
                return SearchResults.empty(f"No course found matching '{course_name}'")

        # Step 2: Build filter for content search
        filter_fn = self._build_filter(course_title, lesson_number)

        # Step 3: Search course content
        search_limit = limit if limit is not None else self.max_results

        try:
            # Get query embedding
            query_embedding = self._get_embedding(query)

            # Search in content index
            distances, indices = self.content_index.search(
                query_embedding.reshape(1, -1),
                min(search_limit, self.content_index.ntotal)
            )

            # Apply filters and collect results
            documents = []
            metadata = []
            distances_list = []

            for i, idx in enumerate(indices[0]):
                if idx < 0:
                    continue
                doc = self.content_documents[idx]
                meta = self.content_metadata[idx]

                # Apply filters
                if filter_fn and not filter_fn(meta):
                    continue

                documents.append(doc)
                metadata.append(meta)
                distances_list.append(float(distances[0][i]))

            return SearchResults.from_faiss(documents, metadata, distances_list)
        except Exception as e:
            return SearchResults.empty(f"Search error: {str(e)}")

    def _resolve_course_name(self, course_name: str) -> Optional[str]:
        """Use vector search to find best matching course by name"""
        try:
            query_embedding = self._get_embedding(course_name)
            distances, indices = self.catalog_index.search(
                query_embedding.reshape(1, -1),
                1
            )

            if indices[0][0] >= 0 and self.catalog_metadata:
                return self.catalog_metadata[indices[0][0]].get('title')
        except Exception as e:
            print(f"Error resolving course name: {e}")

        return None

    def _build_filter(self, course_title: Optional[str], lesson_number: Optional[int]):
        """Build filter function from search parameters"""
        if not course_title and lesson_number is None:
            return None

        def filter_fn(metadata: Dict) -> bool:
            if course_title and metadata.get('course_title') != course_title:
                return False
            if lesson_number is not None and metadata.get('lesson_number') != lesson_number:
                return False
            return True

        return filter_fn

    def add_course_metadata(self, course: Course):
        """Add course information to the catalog for semantic search"""
        course_text = course.title

        # Build lessons metadata
        lessons_metadata = []
        for lesson in course.lessons:
            lessons_metadata.append({
                "lesson_number": lesson.lesson_number,
                "lesson_title": lesson.title,
                "lesson_link": lesson.lesson_link
            })

        metadata = {
            "title": course.title,
            "instructor": course.instructor,
            "course_link": course.course_link,
            "lessons_json": json.dumps(lessons_metadata),
            "lesson_count": len(course.lessons)
        }

        # Get embedding
        embedding = self._get_embedding(course_text)

        # Add to index
        self.catalog_index.add(embedding.reshape(1, -1))
        self.catalog_documents.append(course_text)
        self.catalog_metadata.append(metadata)

        # Save to disk
        self._save_index()

    def add_course_content(self, chunks: List[CourseChunk]):
        """Add course content chunks to the vector store"""
        if not chunks:
            return

        documents = [chunk.content for chunk in chunks]
        metadatas = [{
            "course_title": chunk.course_title,
            "lesson_number": chunk.lesson_number,
            "chunk_index": chunk.chunk_index
        } for chunk in chunks]

        # Get embeddings
        embeddings = self._get_embeddings(documents)

        # Add to index
        self.content_index.add(embeddings)
        self.content_documents.extend(documents)
        self.content_metadata.extend(metadatas)

        # Save to disk
        self._save_index()

    def clear_all_data(self):
        """Clear all data from both indexes"""
        self.catalog_index.reset()
        self.content_index.reset()
        self.catalog_documents = []
        self.catalog_metadata = []
        self.content_documents = []
        self.content_metadata = []
        self._save_index()

    def get_existing_course_titles(self) -> List[str]:
        """Get all existing course titles from the vector store"""
        return [meta.get('title', '') for meta in self.catalog_metadata if meta.get('title')]

    def get_course_count(self) -> int:
        """Get the total number of courses in the vector store"""
        return self.catalog_index.ntotal

    def get_all_courses_metadata(self) -> List[Dict[str, Any]]:
        """Get metadata for all courses in the vector store"""
        parsed_metadata = []
        for metadata in self.catalog_metadata:
            course_meta = metadata.copy()
            if 'lessons_json' in course_meta:
                course_meta['lessons'] = json.loads(course_meta['lessons_json'])
                del course_meta['lessons_json']
            parsed_metadata.append(course_meta)
        return parsed_metadata

    def get_course_link(self, course_title: str) -> Optional[str]:
        """Get course link for a given course title"""
        for metadata in self.catalog_metadata:
            if metadata.get('title') == course_title:
                return metadata.get('course_link')
        return None

    def get_lesson_link(self, course_title: str, lesson_number: int) -> Optional[str]:
        """Get lesson link for a given course title and lesson number"""
        for metadata in self.catalog_metadata:
            if metadata.get('title') == course_title:
                lessons_json = metadata.get('lessons_json')
                if lessons_json:
                    lessons = json.loads(lessons_json)
                    for lesson in lessons:
                        if lesson.get('lesson_number') == lesson_number:
                            return lesson.get('lesson_link')
        return None
