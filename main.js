// Global state
let selectedFile = null;

// DOM Elements
const uploadArea = document.getElementById('upload-area');
const fileInput = document.getElementById('file-input');
const fileInfo = document.getElementById('file-info');
const fileNameText = document.getElementById('file-name-text');
const removeFileBtn = document.getElementById('remove-file');
const uploadForm = document.getElementById('upload-form');
const classifyBtn = document.getElementById('classify-btn');
const resultsSection = document.getElementById('results-section');
const loadingOverlay = document.getElementById('loading-overlay');
const modelStatus = document.getElementById('model-status');

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    checkHealth();
    setupEventListeners();
});

// Check API health
async function checkHealth() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();
        
        if (data.status === 'healthy' && data.model_loaded) {
            modelStatus.innerHTML = '<i class="fas fa-check-circle"></i> Model Ready';
            modelStatus.className = 'badge status-healthy';
        } else {
            modelStatus.innerHTML = '<i class="fas fa-exclamation-triangle"></i> Model Not Loaded';
            modelStatus.className = 'badge status-loading';
            showNotification('Please train the model first (run train_model.py)', 'warning');
        }
    } catch (error) {
        modelStatus.innerHTML = '<i class="fas fa-times-circle"></i> API Error';
        modelStatus.className = 'badge status-loading';
        console.error('Health check failed:', error);
    }
}

// Setup event listeners
function setupEventListeners() {
    // Click to upload
    uploadArea.addEventListener('click', () => {
        fileInput.click();
    });
    
    // File selection
    fileInput.addEventListener('change', handleFileSelect);
    
    // Drag and drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });
    
    // Remove file
    removeFileBtn.addEventListener('click', clearFile);
    
    // Form submission
    uploadForm.addEventListener('submit', handleSubmit);
}

// Handle file selection
function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        handleFile(file);
    }
}

// Handle file
function handleFile(file) {
    // Check file type
    if (!file.name.endsWith('.pdf')) {
        showNotification('Please select a PDF file', 'error');
        return;
    }
    
    // Check file size (16MB)
    if (file.size > 16 * 1024 * 1024) {
        showNotification('File size exceeds 16MB', 'error');
        return;
    }
    
    selectedFile = file;
    
    // Update UI
    uploadArea.style.display = 'none';
    fileInfo.style.display = 'flex';
    fileNameText.textContent = file.name;
    classifyBtn.disabled = false;
}

// Clear file
function clearFile() {
    selectedFile = null;
    fileInput.value = '';
    uploadArea.style.display = 'block';
    fileInfo.style.display = 'none';
    classifyBtn.disabled = true;
    resultsSection.style.display = 'none';
}

// Handle form submission
async function handleSubmit(e) {
    e.preventDefault();
    
    if (!selectedFile) {
        showNotification('Please select a file', 'error');
        return;
    }
    
    // Show loading
    loadingOverlay.style.display = 'flex';
    
    // Create form data
    const formData = new FormData();
    formData.append('file', selectedFile);
    
    try {
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayResults(data);
            showNotification('Classification complete!', 'success');
        } else {
            showNotification(data.error || 'Classification failed', 'error');
        }
    } catch (error) {
        console.error('Error:', error);
        showNotification('An error occurred during classification', 'error');
    } finally {
        loadingOverlay.style.display = 'none';
    }
}

// Display results
function displayResults(data) {
    const { results, metadata, structure } = data;
    
    // Show results section
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth' });
    
    // Classification type
    const typeElement = document.getElementById('classification-type');
    typeElement.textContent = results.classification_type;
    typeElement.className = `classification-type-badge ${results.classification_type === 'Multi-Class' ? 'multi-class' : 'multi-label'}`;
    
    // Document info
    displayDocumentInfo(metadata, structure);
    
    // Predicted labels
    displayPredictedLabels(results.predicted_labels);
    
    // All probabilities
    displayAllProbabilities(results.all_probabilities);
    
    // Enhanced info (ChromaDB)
    if (results.enhanced_info) {
        displayEnhancedInfo(results.enhanced_info);
    }
    
    // Text preview
    displayTextPreview(results.text_preview);
}

// Display document info
function displayDocumentInfo(metadata, structure) {
    const container = document.getElementById('document-info');
    
    let html = '<h4><i class="fas fa-info-circle"></i> Document Information</h4>';
    
    if (metadata.title) {
        html += `<p><strong>Title:</strong> ${metadata.title}</p>`;
    }
    
    html += `
        <p><strong>Word Count:</strong> ${metadata.word_count.toLocaleString()}</p>
        <p><strong>Structure:</strong> ${structure.type} (${structure.reason})</p>
    `;
    
    if (structure.num_sections > 1) {
        html += `<p><strong>Sections:</strong> ${structure.num_sections}</p>`;
    }
    
    container.innerHTML = html;
}

// Display predicted labels
function displayPredictedLabels(labels) {
    const container = document.getElementById('predicted-labels');
    
    let html = '';
    
    labels.forEach((item, index) => {
        const isPrimary = index === 0 || item.is_primary;
        const icon = getCategoryIcon(item.label);
        
        html += `
            <div class="prediction-item ${isPrimary ? 'primary' : ''}">
                <div class="prediction-label">
                    <i class="${icon}"></i>
                    <span>${item.label}</span>
                </div>
                <div class="prediction-confidence">${item.percentage}</div>
            </div>
        `;
    });
    
    container.innerHTML = html;
}

// Display all probabilities
function displayAllProbabilities(probabilities) {
    const container = document.getElementById('all-probabilities');
    
    let html = '';
    
    probabilities.forEach(item => {
        const percentage = item.confidence * 100;
        
        html += `
            <div class="probability-item">
                <div class="probability-label">
                    <span>${item.label}</span>
                    <span>${item.percentage}</span>
                </div>
                <div class="probability-bar">
                    <div class="probability-fill" style="width: ${percentage}%">
                    </div>
                </div>
            </div>
        `;
    });
    
    container.innerHTML = html;
}

// Display enhanced info (ChromaDB)
function displayEnhancedInfo(info) {
    const container = document.getElementById('enhanced-info');
    const detailsContainer = document.getElementById('enhanced-details');
    
    container.style.display = 'block';
    
    let html = `
        <div class="enhanced-stat">
            <div class="enhanced-stat-label">Enhanced Confidence</div>
            <div class="enhanced-stat-value">${info.enhanced_confidence}</div>
        </div>
        <div class="enhanced-stat">
            <div class="enhanced-stat-label">Label Agreement</div>
            <div class="enhanced-stat-value">${info.label_agreement}</div>
        </div>
        <div class="enhanced-stat">
            <div class="enhanced-stat-label">Similarity Score</div>
            <div class="enhanced-stat-value">${info.similarity_score}</div>
        </div>
    `;
    
    detailsContainer.innerHTML = html;
    
    // Similar articles
    if (info.similar_articles && info.similar_articles.length > 0) {
        html = '<h5 style="margin: 1.5rem 0 1rem; color: var(--text-secondary);">Similar Articles in Database</h5>';
        html += '<div class="similar-articles">';
        
        info.similar_articles.forEach(article => {
            html += `
                <div class="similar-article">
                    <div class="similar-article-label">${article.label}</div>
                    <div class="similar-article-text">${article.text}</div>
                </div>
            `;
        });
        
        html += '</div>';
        detailsContainer.innerHTML += html;
    }
}

// Display text preview
function displayTextPreview(text) {
    const container = document.getElementById('text-preview');
    container.textContent = text;
}

// Get category icon
function getCategoryIcon(category) {
    const icons = {
        'BUSINESS': 'fas fa-briefcase',
        'ENTERTAINMENT': 'fas fa-film',
        'HEALTH': 'fas fa-heartbeat',
        'NATION': 'fas fa-flag',
        'SCIENCE': 'fas fa-flask',
        'SPORTS': 'fas fa-futbol',
        'TECHNOLOGY': 'fas fa-microchip',
        'WORLD': 'fas fa-globe'
    };
    
    return icons[category] || 'fas fa-newspaper';
}

// Show notification
function showNotification(message, type = 'info') {
    // You can implement a toast notification here
    // For now, using console
    console.log(`[${type.toUpperCase()}] ${message}`);
    
    // Optional: Use browser alert for errors
    if (type === 'error') {
        alert(message);
    }
}

// Utility: Format number
function formatNumber(num) {
    return num.toLocaleString();
}

// Utility: Format percentage
function formatPercentage(num) {
    return `${(num * 100).toFixed(2)}%`;
}