// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const browseBtn = document.getElementById('browseBtn');
const processBtn = document.getElementById('processBtn');
const loadingOverlay = document.getElementById('loadingOverlay');
const errorMessage = document.getElementById('errorMessage');
const thresholdSlider = document.getElementById('threshold');
const thresholdValue = document.getElementById('thresholdValue');
const originalImageWrapper = document.getElementById('originalImageWrapper');
const processedImageWrapper = document.getElementById('processedImageWrapper');
const downloadContainer = document.getElementById('downloadContainer');
const downloadBtn = document.getElementById('downloadBtn');
const colorPickerContainer = document.getElementById('colorPickerContainer');
const customColorInput = document.getElementById('customColor');

let selectedFile = null;
let processedFilename = null;

// Threshold slider
thresholdSlider.addEventListener('input', (e) => {
    const value = (e.target.value / 100).toFixed(2);
    thresholdValue.textContent = value;
});

// Background color radio change
document.querySelectorAll('input[name="background"]').forEach(radio => {
    radio.addEventListener('change', (e) => {
        if (e.target.value === 'custom') {
            colorPickerContainer.style.display = 'block';
        } else {
            colorPickerContainer.style.display = 'none';
        }
    });
});

// File upload handlers
uploadArea.addEventListener('click', () => {
    fileInput.click();
});

browseBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
});

fileInput.addEventListener('change', (e) => {
    handleFile(e.target.files[0]);
});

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
    
    const file = e.dataTransfer.files[0];
    handleFile(file);
});

function handleFile(file) {
    if (!file) return;
    
    // Validate file type
    const validTypes = ['image/jpeg', 'image/png', 'image/jpg'];
    if (!validTypes.includes(file.type)) {
        showError('Please upload a valid image file (JPG or PNG)');
        return;
    }
    
    // Validate file size (20MB)
    if (file.size > 20 * 1024 * 1024) {
        showError('File size must be less than 20MB');
        return;
    }
    
    selectedFile = file;
    
    // Update UI
    uploadArea.classList.add('file-selected');
    const uploadContent = uploadArea.querySelector('.upload-content');
    uploadContent.innerHTML = `
        <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
            <polyline points="22 4 12 14.01 9 11.01"></polyline>
        </svg>
        <p>${file.name}</p>
        <p class="file-limit">${(file.size / (1024 * 1024)).toFixed(2)} MB</p>
    `;
    
    // Display original image
    displayOriginalImage(file);
    
    // Enable process button
    processBtn.disabled = false;
    
    // Hide error
    hideError();
}

function displayOriginalImage(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        originalImageWrapper.innerHTML = `<img src="${e.target.result}" alt="Original Image">`;
    };
    reader.readAsDataURL(file);
}

// Process button
processBtn.addEventListener('click', async () => {
    if (!selectedFile) return;
    
    // Get configuration
    const modelType = document.querySelector('input[name="model"]:checked').value;
    const backgroundType = document.querySelector('input[name="background"]:checked').value;
    const threshold = thresholdSlider.value / 100;
    
    let backgroundColor = backgroundType;
    if (backgroundType === 'custom') {
        backgroundColor = customColorInput.value;
    }
    
    // Show loading
    loadingOverlay.style.display = 'flex';
    hideError();
    
    // Prepare form data
    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('model_type', modelType);
    formData.append('background_color', backgroundColor);
    formData.append('threshold', threshold);
    
    try {
        const response = await fetch('/process', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (response.ok && data.success) {
            // Display processed image
            processedImageWrapper.innerHTML = `<img src="${data.image}" alt="Processed Image">`;
            processedFilename = data.filename;
            
            // Show download button
            downloadContainer.style.display = 'block';
        } else {
            showError(data.error || 'Failed to process image');
        }
    } catch (error) {
        showError('Network error: ' + error.message);
    } finally {
        loadingOverlay.style.display = 'none';
    }
});

// Download button
downloadBtn.addEventListener('click', () => {
    if (processedFilename) {
        window.location.href = `/download/${processedFilename}`;
    }
});

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.style.display = 'block';
    setTimeout(() => {
        hideError();
    }, 5000);
}

function hideError() {
    errorMessage.style.display = 'none';
}

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    console.log('Background Removal App initialized');
});
