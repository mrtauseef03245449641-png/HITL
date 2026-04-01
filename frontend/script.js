// API base URL - use relative path to work from any host
const API_URL = '/api';

// Global state
let currentSessionId = null;

// DOM elements
let chatMessages, chatInput, sendButton, totalCourses, courseTitles;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    // Get DOM elements after page loads
    chatMessages = document.getElementById('chatMessages');
    chatInput = document.getElementById('chatInput');
    sendButton = document.getElementById('sendButton');
    totalCourses = document.getElementById('totalCourses');
    courseTitles = document.getElementById('courseTitles');

    setupEventListeners();
    setupUploadListeners();
    initSession();
    loadCourseStats();
});

// Session Management
function initSession() {
    // Try to load existing session from localStorage
    const savedSessionId = localStorage.getItem('chat_session_id');

    if (savedSessionId) {
        // Load existing session
        currentSessionId = savedSessionId;
        loadSessionHistory(currentSessionId);
    } else {
        // Create new session
        createNewSession();
    }
}

async function loadSessionHistory(sessionId) {
    try {
        const response = await fetch(`${API_URL}/session/${sessionId}`);
        if (!response.ok) {
            // Session not found, create new one
            createNewSession();
            return;
        }

        const data = await response.json();

        if (data.messages && data.messages.length > 0) {
            // Display existing messages
            data.messages.forEach(msg => {
                addMessage(msg.content, msg.role);
            });
        } else {
            createNewSession();
        }
    } catch (error) {
        console.error('Error loading session:', error);
        createNewSession();
    }
}

function createNewSession() {
    // Create session via API (will persist to disk)
    fetch(`${API_URL}/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: 'init', session_id: null })
    })
    .then(res => res.json())
    .then(data => {
        currentSessionId = data.session_id;
        localStorage.setItem('chat_session_id', currentSessionId);
    })
    .catch(err => console.error('Error creating session:', err));
}

function saveSession() {
    if (currentSessionId) {
        localStorage.setItem('chat_session_id', currentSessionId);
    }
}

// Event Listeners
function setupEventListeners() {
    // Chat functionality
    sendButton.addEventListener('click', sendMessage);
    chatInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') sendMessage();
    });
    
    
    // Suggested questions
    document.querySelectorAll('.suggested-item').forEach(button => {
        button.addEventListener('click', (e) => {
            const question = e.target.getAttribute('data-question');
            chatInput.value = question;
            sendMessage();
        });
    });
}


// Chat Functions
async function sendMessage() {
    const query = chatInput.value.trim();
    if (!query) return;

    // Disable input
    chatInput.value = '';
    chatInput.disabled = true;
    sendButton.disabled = true;

    // Add user message
    addMessage(query, 'user');

    // Add loading message - create a unique container for it
    const loadingMessage = createLoadingMessage();
    chatMessages.appendChild(loadingMessage);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    try {
        const response = await fetch(`${API_URL}/query`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                query: query,
                session_id: currentSessionId
            })
        });

        if (!response.ok) throw new Error('Query failed');

        const data = await response.json();
        
        // Update session ID if new
        if (!currentSessionId) {
            currentSessionId = data.session_id;
        }

        // Replace loading message with response
        loadingMessage.remove();
        addMessage(data.answer, 'assistant', data.sources, data.qa_report);

    } catch (error) {
        // Replace loading message with error
        loadingMessage.remove();
        addMessage(`Error: ${error.message}`, 'assistant');
    } finally {
        chatInput.disabled = false;
        sendButton.disabled = false;
        chatInput.focus();
    }
}

function createLoadingMessage() {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant';
    messageDiv.innerHTML = `
        <div class="message-content">
            <div class="loading">
                <span></span>
                <span></span>
                <span></span>
            </div>
        </div>
    `;
    return messageDiv;
}

function addMessage(content, type, sources = null, qaReport = null, isWelcome = false) {
    const messageId = Date.now();
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${type}${isWelcome ? ' welcome-message' : ''}`;
    messageDiv.id = `message-${messageId}`;

    // Convert markdown to HTML for assistant messages
    const displayContent = type === 'assistant' ? marked.parse(content) : escapeHtml(content);

    let html = `<div class="message-content">${displayContent}</div>`;

    // Add sources if available
    if (sources && sources.length > 0) {
        html += `
            <details class="sources-collapsible">
                <summary class="sources-header">Sources</summary>
                <div class="sources-content">${sources.join(', ')}</div>
            </details>
        `;
    }

    // Add QA Report and HITL verification if available
    if (qaReport && type === 'assistant') {
        const confidenceClass = qaReport.confidence_level || 'unverified';
        const confidenceScore = Math.round((qaReport.confidence_score || 0) * 100);
        const needsReview = qaReport.requires_human_review || false;

        html += `
            <div class="qa-report" data-response-id="${qaReport.response_id}">
                <div class="qa-header">
                    <span class="qa-badge ${confidenceClass}">${confidenceClass.toUpperCase()} (${confidenceScore}%)</span>
                    ${needsReview ? '<span class="qa-badge needs-review">NEEDS REVIEW</span>' : ''}
                </div>
                <div class="qa-details">
                    <div class="qa-sources">
                        <strong>Sources:</strong> ${(qaReport.sources || []).map(s => s.name).join(', ') || 'None'}
                    </div>
                </div>
                ${needsReview ? `
                <div class="hitl-controls">
                    <button class="hitl-btn approve-btn" onclick="submitHITLFeedback('${qaReport.response_id}', true)">
                        Approve
                    </button>
                    <button class="hitl-btn reject-btn" onclick="submitHITLFeedback('${qaReport.response_id}', false)">
                        Reject
                    </button>
                </div>
                ` : ''}
            </div>
        `;
    }

    messageDiv.innerHTML = html;
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    return messageId;
}

// Helper function to escape HTML for user messages
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Removed removeMessage function - no longer needed since we handle loading differently

async function createNewSession() {
    currentSessionId = null;
    chatMessages.innerHTML = '';
    addMessage('Welcome to the Course Materials Assistant! I can help you with questions about courses, lessons and specific content. What would you like to know?', 'assistant', null, true);
}

// Load course statistics
async function loadCourseStats() {
    try {
        console.log('Loading course stats...');
        const response = await fetch(`${API_URL}/courses`);
        if (!response.ok) throw new Error('Failed to load course stats');
        
        const data = await response.json();
        console.log('Course data received:', data);
        
        // Update stats in UI
        if (totalCourses) {
            totalCourses.textContent = data.total_courses;
        }
        
        // Update course titles
        if (courseTitles) {
            if (data.course_titles && data.course_titles.length > 0) {
                courseTitles.innerHTML = data.course_titles
                    .map(title => `<div class="course-title-item">${title}</div>`)
                    .join('');
            } else {
                courseTitles.innerHTML = '<span class="no-courses">No courses available</span>';
            }
        }
        
    } catch (error) {
        console.error('Error loading course stats:', error);
        // Set default values on error
        if (totalCourses) {
            totalCourses.textContent = '0';
        }
        if (courseTitles) {
            courseTitles.innerHTML = '<span class="error">Failed to load courses</span>';
        }
    }
}

// Upload functionality
let uploadBtn, uploadModal, closeModal, uploadForm, uploadStatus;

function setupUploadListeners() {
    uploadBtn = document.getElementById('uploadBtn');
    uploadModal = document.getElementById('uploadModal');
    closeModal = document.querySelector('.close-modal');
    uploadForm = document.getElementById('uploadForm');
    uploadStatus = document.getElementById('uploadStatus');

    // Open modal
    if (uploadBtn) {
        uploadBtn.addEventListener('click', () => {
            uploadModal.style.display = 'block';
        });
    }

    // Close modal
    if (closeModal) {
        closeModal.addEventListener('click', () => {
            uploadModal.style.display = 'none';
        });
    }

    // Close modal on outside click
    window.addEventListener('click', (e) => {
        if (e.target === uploadModal) {
            uploadModal.style.display = 'none';
        }
    });

    // Handle form submit
    if (uploadForm) {
        uploadForm.addEventListener('submit', async (e) => {
            e.preventDefault();

            const fileInput = document.getElementById('pdfFile');
            const courseTitleInput = document.getElementById('courseTitle');
            const courseLinkInput = document.getElementById('courseLink');
            const instructorInput = document.getElementById('instructor');

            if (!fileInput.files[0]) {
                showUploadStatus('Please select a PDF file', 'error');
                return;
            }

            const formData = new FormData();
            formData.append('file', fileInput.files[0]);

            if (courseTitleInput.value) {
                formData.append('course_title', courseTitleInput.value);
            }
            if (courseLinkInput.value) {
                formData.append('course_link', courseLinkInput.value);
            }
            if (instructorInput.value) {
                formData.append('instructor', instructorInput.value);
            }

            showUploadStatus('Processing PDF...', '');

            try {
                const response = await fetch('/api/upload-pdf', {
                    method: 'POST',
                    body: formData
                });

                const data = await response.json();

                if (data.success) {
                    showUploadStatus(data.message + '\n\nSummary saved to project_summary folder.', 'success');
                    // Reload course stats
                    loadCourseStats();
                    // Clear form
                    uploadForm.reset();
                    // Close modal after delay
                    setTimeout(() => {
                        uploadModal.style.display = 'none';
                    }, 2000);
                } else {
                    showUploadStatus(data.message, 'error');
                }
            } catch (error) {
                showUploadStatus('Error: ' + error.message, 'error');
            }
        });
    }
}

function showUploadStatus(message, type) {
    if (uploadStatus) {
        uploadStatus.textContent = message;
        uploadStatus.className = 'upload-status ' + type;
    }
}

// HITL Feedback Functions
async function submitHITLFeedback(responseId, approved) {
    try {
        const response = await fetch(`${API_URL}/qa/feedback`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                response_id: responseId,
                approved: approved,
                feedback: approved ? 'Approved by user' : 'Rejected by user'
            })
        });

        const data = await response.json();

        if (data.success) {
            // Update the UI to show the feedback was received
            const qaReportEl = document.querySelector(`[data-response-id="${responseId}"]`);
            if (qaReportEl) {
                const hitlControls = qaReportEl.querySelector('.hitl-controls');
                if (hitlControls) {
                    hitlControls.innerHTML = `<span class="feedback-${approved ? 'approved' : 'rejected'}">${approved ? '✓ Approved' : '✗ Rejected'}</span>`;
                }
            }
        }
    } catch (error) {
        console.error('Error submitting HITL feedback:', error);
    }
}

// Add to initialization
document.addEventListener('DOMContentLoaded', () => {
    // Get DOM elements after page loads
    chatMessages = document.getElementById('chatMessages');
    chatInput = document.getElementById('chatInput');
    sendButton = document.getElementById('sendButton');
    totalCourses = document.getElementById('totalCourses');
    courseTitles = document.getElementById('courseTitles');

    setupEventListeners();
    setupUploadListeners();
    createNewSession();
    loadCourseStats();
});