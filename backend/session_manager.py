import json
import os
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict


SESSION_FILE = "./sessions.json"


@dataclass
class Message:
    """Represents a single message in a conversation"""
    role: str     # "user" or "assistant"
    content: str  # The message content


class SessionManager:
    """Manages conversation sessions and message history with disk persistence"""

    def __init__(self, max_history: int = 5):
        self.max_history = max_history
        self.sessions: Dict[str, List[Message]] = {}
        self.session_counter = 0
        self._load_sessions()

    def _load_sessions(self):
        """Load sessions from disk"""
        if os.path.exists(SESSION_FILE):
            try:
                with open(SESSION_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.session_counter = data.get('counter', 0)
                    for session_id, messages in data.get('sessions', {}).items():
                        self.sessions[session_id] = [
                            Message(role=m['role'], content=m['content'])
                            for m in messages
                        ]
            except Exception as e:
                print(f"Error loading sessions: {e}")
                self.sessions = {}
                self.session_counter = 0

    def _save_sessions(self):
        """Save sessions to disk"""
        try:
            data = {
                'counter': self.session_counter,
                'sessions': {
                    sid: [{'role': m.role, 'content': m.content} for m in messages]
                    for sid, messages in self.sessions.items()
                }
            }
            with open(SESSION_FILE, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error saving sessions: {e}")

    def create_session(self) -> str:
        """Create a new conversation session"""
        self.session_counter += 1
        session_id = f"session_{self.session_counter}"
        self.sessions[session_id] = []
        self._save_sessions()
        return session_id

    def add_message(self, session_id: str, role: str, content: str):
        """Add a message to the conversation history"""
        if session_id not in self.sessions:
            self.sessions[session_id] = []

        message = Message(role=role, content=content)
        self.sessions[session_id].append(message)

        # Keep conversation history within limits
        if len(self.sessions[session_id]) > self.max_history * 2:
            self.sessions[session_id] = self.sessions[session_id][-self.max_history * 2:]

        self._save_sessions()

    def add_exchange(self, session_id: str, user_message: str, assistant_message: str):
        """Add a complete question-answer exchange"""
        self.add_message(session_id, "user", user_message)
        self.add_message(session_id, "assistant", assistant_message)

    def get_conversation_history(self, session_id: Optional[str]) -> Optional[str]:
        """Get formatted conversation history for a session"""
        if not session_id or session_id not in self.sessions:
            return None

        messages = self.sessions[session_id]
        if not messages:
            return None

        # Format messages for context
        formatted_messages = []
        for msg in messages:
            formatted_messages.append(f"{msg.role.title()}: {msg.content}")

        return "\n".join(formatted_messages)

    def get_session_messages(self, session_id: str) -> List[Dict]:
        """Get all messages in a session for frontend display"""
        if session_id not in self.sessions:
            return []
        return [{'role': m.role, 'content': m.content} for m in self.sessions[session_id]]

    def get_all_sessions(self) -> List[str]:
        """Get list of all session IDs"""
        return list(self.sessions.keys())

    def clear_session(self, session_id: str):
        """Clear all messages from a session"""
        if session_id in self.sessions:
            self.sessions[session_id] = []
            self._save_sessions()

    def delete_session(self, session_id: str):
        """Delete a session entirely"""
        if session_id in self.sessions:
            del self.sessions[session_id]
            self._save_sessions()
