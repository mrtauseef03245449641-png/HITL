"""
QA Protocols for Agentic RAG System
Implements quality assurance features including source verification,
confidence scoring, and Human-in-the-Loop (HITL) verification workflow
"""
from typing import Dict, Any, List, Optional, Tuple
from enum import Enum
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json


class ConfidenceLevel(Enum):
    """Confidence levels for response quality"""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNVERIFIED = "unverified"


class SourceType(Enum):
    """Types of information sources"""
    COURSE_MATERIAL = "course_material"
    WIKIPEDIA = "wikipedia"
    DUCKDUCKGO = "duckduckgo"
    UNKNOWN = "unknown"


@dataclass
class Source:
    """Represents a single source of information"""
    name: str
    url: Optional[str] = None
    source_type: SourceType = SourceType.UNKNOWN
    reliability_score: float = 0.5  # 0.0 to 1.0
    content_preview: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "url": self.url,
            "source_type": self.source_type.value,
            "reliability_score": self.reliability_score
        }


@dataclass
class VerificationResult:
    """Result of source verification"""
    is_verified: bool
    confidence: ConfidenceLevel
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)


@dataclass
class QAReport:
    """Quality Assurance report for a response"""
    response_id: str
    timestamp: str
    confidence_level: ConfidenceLevel
    confidence_score: float  # 0.0 to 1.0
    sources: List[Source]
    verification_result: VerificationResult
    requires_human_review: bool
    hitl_status: str = "pending"  # pending, approved, rejected
    human_feedback: Optional[str] = None


class SourceVerifier:
    """Verifies the reliability of information sources"""

    # Reliability weights for different source types
    SOURCE_WEIGHTS = {
        SourceType.COURSE_MATERIAL: 0.9,  # Course materials are highly reliable
        SourceType.WIKIPEDIA: 0.7,  # Wikipedia is generally reliable but can be edited
        SourceType.DUCKDUCKGO: 0.6,  # Web search varies in reliability
        SourceType.UNKNOWN: 0.3  # Unknown sources get low weight
    }

    # Known reliable domains
    RELIABLE_DOMAINS = {
        "wikipedia.org",
        "github.com",
        "stackoverflow.com",
        "medium.com",
        "arxiv.org",
        "pubmed.ncbi.nlm.nih.gov",
        "ieee.org",
        "acm.org",
        "nature.com",
        "sciencemag.org"
    }

    @classmethod
    def classify_source(cls, source_name: str, url: Optional[str] = None) -> Tuple[SourceType, float]:
        """Classify a source and determine its reliability"""
        name_lower = source_name.lower()
        url_lower = url.lower() if url else ""

        # Check for course material
        if "lesson" in name_lower or "course" in name_lower:
            return SourceType.COURSE_MATERIAL, cls.SOURCE_WEIGHTS[SourceType.COURSE_MATERIAL]

        # Check for Wikipedia
        if "wikipedia" in name_lower or "wikipedia.org" in url_lower:
            return SourceType.WIKIPEDIA, cls.SOURCE_WEIGHTS[SourceType.WIKIPEDIA]

        # Check for DuckDuckGo
        if "duckduckgo" in name_lower or "ddg" in name_lower:
            return SourceType.DUCKDUCKGO, cls.SOURCE_WEIGHTS[SourceType.DUCKDUCKGO]

        # Check URL domain reliability
        if url_lower:
            for domain in cls.RELIABLE_DOMAINS:
                if domain in url_lower:
                    return SourceType.UNKNOWN, 0.7

        return SourceType.UNKNOWN, cls.SOURCE_WEIGHTS[SourceType.UNKNOWN]

    @classmethod
    def verify_source(cls, source: Source) -> VerificationResult:
        """Verify a single source"""
        issues = []
        suggestions = []

        # Check if source has a name
        if not source.name or source.name == "unknown":
            issues.append("Source name is missing or unknown")
            suggestions.append("Add a clear source name")

        # Check reliability score
        if source.reliability_score < 0.5:
            issues.append(f"Low reliability score: {source.reliability_score}")
            suggestions.append("Cross-reference with more reliable sources")

        # Check if URL is present for web sources
        if source.source_type in [SourceType.WIKIPEDIA, SourceType.DUCKDUCKGO]:
            if not source.url:
                issues.append("No URL provided for web source")
                suggestions.append("Include source URL for verification")

        is_verified = len(issues) == 0 and source.reliability_score >= 0.5

        # Determine confidence
        if is_verified and source.reliability_score >= 0.7:
            confidence = ConfidenceLevel.HIGH
        elif is_verified and source.reliability_score >= 0.5:
            confidence = ConfidenceLevel.MEDIUM
        else:
            confidence = ConfidenceLevel.LOW

        return VerificationResult(
            is_verified=is_verified,
            confidence=confidence,
            issues=issues,
            suggestions=suggestions
        )


class ConfidenceScorer:
    """Calculates confidence scores for responses"""

    @staticmethod
    def calculate_confidence(
        response: str,
        sources: List,
        has_course_sources: bool,
        has_web_sources: bool
    ) -> Tuple[ConfidenceLevel, float]:
        """
        Calculate confidence score for a response

        Args:
            response: The generated response text
            sources: List of sources used (can be strings or Source objects)
            has_course_sources: Whether response used course materials
            has_web_sources: Whether response used web search

        Returns:
            Tuple of (ConfidenceLevel, score 0.0-1.0)
        """
        score = 0.0

        # Base score for having a response
        if response and len(response) > 10:
            score += 0.2

        # Score for having sources
        if sources:
            score += 0.2

            # Calculate average source reliability (handle both strings and Source objects)
            total_reliability = 0.0
            for s in sources:
                if hasattr(s, 'reliability_score'):
                    total_reliability += s.reliability_score
                else:
                    # String source - assign default reliability
                    total_reliability += 0.5

            if sources:
                avg_reliability = total_reliability / len(sources)
                score += avg_reliability * 0.3

        # Bonus for course materials (most reliable for this system)
        if has_course_sources:
            score += 0.2

        # Bonus for having multiple source types (cross-verification)
        if has_course_sources and has_web_sources:
            score += 0.1

        # Cap at 1.0
        score = min(score, 1.0)

        # Determine level
        if score >= 0.75:
            level = ConfidenceLevel.HIGH
        elif score >= 0.5:
            level = ConfidenceLevel.MEDIUM
        elif score >= 0.25:
            level = ConfidenceLevel.LOW
        else:
            level = ConfidenceLevel.UNVERIFIED

        return level, score


class QAProtocol:
    """Main QA Protocol handler with HITL workflow"""

    # Threshold for requiring human review
    HITL_THRESHOLD = 0.5

    def __init__(self):
        self.qa_reports: Dict[str, QAReport] = {}

    def generate_response_id(self, query: str) -> str:
        """Generate a unique ID for a response"""
        timestamp = datetime.now().isoformat()
        data = f"{query}:{timestamp}"
        return hashlib.md5(data.encode()).hexdigest()[:12]

    def create_qa_report(
        self,
        response_id: str,
        response: str,
        sources: List[str],
        confidence_level: ConfidenceLevel,
        confidence_score: float
    ) -> QAReport:
        """Create a QA report for a response"""
        # Convert source strings to Source objects
        source_objects = []
        has_course = False
        has_web = False

        for src in sources:
            # Try to classify the source
            source_type, reliability = SourceVerifier.classify_source(src)
            source_obj = Source(
                name=src,
                source_type=source_type,
                reliability_score=reliability
            )
            source_objects.append(source_obj)

            if source_type == SourceType.COURSE_MATERIAL:
                has_course = True
            elif source_type in [SourceType.WIKIPEDIA, SourceType.DUCKDUCKGO]:
                has_web = True

        # Verify all sources
        verification_result = VerificationResult(
            is_verified=True,
            confidence=confidence_level,
            issues=[],
            suggestions=[]
        )

        for source_obj in source_objects:
            result = SourceVerifier.verify_source(source_obj)
            if not result.is_verified:
                verification_result.is_verified = False
                verification_result.issues.extend(result.issues)
                verification_result.suggestions.extend(result.suggestions)

        # Determine if human review is required
        requires_review = (
            confidence_score < self.HITL_THRESHOLD or
            not verification_result.is_verified or
            (not has_course and has_web)  # Web-only sources need review
        )

        report = QAReport(
            response_id=response_id,
            timestamp=datetime.now().isoformat(),
            confidence_level=confidence_level,
            confidence_score=confidence_score,
            sources=source_objects,
            verification_result=verification_result,
            requires_human_review=requires_review,
            hitl_status="pending"
        )

        self.qa_reports[response_id] = report
        return report

    def process_hitl_feedback(
        self,
        response_id: str,
        approved: bool,
        feedback: Optional[str] = None
    ) -> QAReport:
        """Process human feedback for a response"""
        if response_id not in self.qa_reports:
            raise ValueError(f"No QA report found for response ID: {response_id}")

        report = self.qa_reports[response_id]
        report.hitl_status = "approved" if approved else "rejected"
        report.human_feedback = feedback

        return report

    def get_report(self, response_id: str) -> Optional[QAReport]:
        """Get a QA report by response ID"""
        return self.qa_reports.get(response_id)

    def get_pending_reviews(self) -> List[QAReport]:
        """Get all reports pending human review"""
        return [
            report for report in self.qa_reports.values()
            if report.hitl_status == "pending" and report.requires_human_review
        ]

    def export_report(self, response_id: str) -> Dict[str, Any]:
        """Export QA report as dictionary"""
        report = self.qa_reports.get(response_id)
        if not report:
            return {}

        return {
            "response_id": report.response_id,
            "timestamp": report.timestamp,
            "confidence_level": report.confidence_level.value,
            "confidence_score": report.confidence_score,
            "sources": [s.to_dict() for s in report.sources],
            "is_verified": report.verification_result.is_verified,
            "issues": report.verification_result.issues,
            "suggestions": report.verification_result.suggestions,
            "requires_human_review": report.requires_human_review,
            "hitl_status": report.hitl_status,
            "human_feedback": report.human_feedback
        }