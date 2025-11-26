// Global state
const state = {
    cameraActive: false,
    selectedJewelry: null,
    jewelryData: {},
    filteredJewelry: {},
    currentFilter: 'all',
    sensitivity: 50,
    showDebug: false,
    quality: 'medium',
    mirror: true,
    stream: null,
    processing: false,
    fps: 0,
    frameCount: 0,
    startTime: Date.now(),
    capturedPhotos: [],
    lastCapturedPhoto: null
};

// DOM elements
const elements = {
    videoFeed: document.getElementById('videoFeed'),
    canvas: document.getElementById('canvas'),
    cameraToggle: document.getElementById('cameraToggle'),
    debugMode: document.getElementById('debugMode'),
    quality: document.getElementById('quality'),
    mirrorMode: document.getElementById('mirrorMode'),
    sensitivity: document.getElementById('sensitivity'),
    sensitivityValue: document.getElementById('sensitivityValue'),
    filterButtons: document.querySelectorAll('.filter-btn'),
    jewelryList: document.getElementById('jewelryList'),
    jewelryCount: document.getElementById('jewelryCount'),
    selectedJewelrySection: document.getElementById('selectedJewelrySection'),
    selectedJewelryPreview: document.getElementById('selectedJewelryPreview'),
    selectedJewelryInfo: document.getElementById('selectedJewelryInfo'),
    selectedJewelryText: document.getElementById('selectedJewelryText'),
    noSelectionInfo: document.querySelector('#noSelectionInfo'),
    captureBtn: document.getElementById('captureBtn'),
    capturePreview: document.getElementById('capturePreview'),
    previewImage: document.getElementById('previewImage'),
    previewJewelry: document.getElementById('previewJewelry'),
    previewTimestamp: document.getElementById('previewTimestamp'),
    downloadPreview: document.getElementById('downloadPreview'),
    donePreview: document.getElementById('donePreview'),
    captureAnother: document.getElementById('captureAnother'),
    photoGallery: document.getElementById('photoGallery'),
    galleryGrid: document.getElementById('galleryGrid'),
    photoCount: document.getElementById('photoCount'),
    clearAllPhotos: document.getElementById('clearAllPhotos'),
    fps: document.getElementById('fps'),
    detectionStatus: document.getElementById('detectionStatus')
};

// API base URL
const API_BASE = '';

// Initialize
async function init() {
    await loadJewelryData();
    setupEventListeners();
    loadCapturedPhotos();
}

// Load jewelry data from API
async function loadJewelryData() {
    try {
        const response = await fetch(`${API_BASE}/api/jewelry`);
        const data = await response.json();
        state.jewelryData = data;
        state.filteredJewelry = data;
        renderJewelryList();
        updateJewelryCount();
    } catch (error) {
        console.error('Error loading jewelry data:', error);
    }
}

// Render jewelry list
function renderJewelryList() {
    elements.jewelryList.innerHTML = '';
    
    Object.entries(state.filteredJewelry).forEach(([id, jewel]) => {
        const item = document.createElement('div');
        item.className = `jewelry-item ${state.selectedJewelry === id ? 'selected' : ''}`;
        item.dataset.jewelryId = id;
        
        const img = document.createElement('img');
        img.src = `${API_BASE}/api/jewelry/${id}/image`;
        img.alt = jewel.name;
        img.onerror = () => {
            img.style.display = 'none';
            const emoji = getJewelryEmoji(jewel.type);
            item.innerHTML = `<div style="font-size: 2rem; text-align: center; width: 60px; height: 60px; display: flex; align-items: center; justify-content: center;">${emoji}</div>`;
        };
        
        const info = document.createElement('div');
        info.className = 'jewelry-item-info';
        info.innerHTML = `
            <h4>${jewel.name}</h4>
            <p>${jewel.type.charAt(0).toUpperCase() + jewel.type.slice(1)}</p>
        `;
        
        item.appendChild(img);
        item.appendChild(info);
        item.addEventListener('click', () => selectJewelry(id));
        
        elements.jewelryList.appendChild(item);
    });
}

// Get emoji for jewelry type
function getJewelryEmoji(type) {
    const emojis = {
        'necklace': '📿',
        'earring': '👂',
        'nose': '👃',
        'ring': '💍'
    };
    return emojis[type] || '💎';
}

// Select jewelry
async function selectJewelry(id) {
    state.selectedJewelry = id;
    const jewel = state.jewelryData[id];
    
    // Update UI
    document.querySelectorAll('.jewelry-item').forEach(item => {
        item.classList.toggle('selected', item.dataset.jewelryId === id);
    });
    
    // Show selected jewelry preview
    elements.selectedJewelrySection.style.display = 'block';
    elements.selectedJewelryPreview.innerHTML = `
        <img src="${API_BASE}/api/jewelry/${id}/image" alt="${jewel.name}" onerror="this.style.display='none'">
    `;
    elements.selectedJewelryInfo.textContent = `Type: ${jewel.type.charAt(0).toUpperCase() + jewel.type.slice(1)}`;
    
    // Update info banner
    elements.selectedJewelryText.textContent = `✨ Trying: ${jewel.name} (${jewel.type})`;
    elements.selectedJewelryInfo.style.display = 'block';
    elements.noSelectionInfo.style.display = 'none';
}

// Filter jewelry
function filterJewelry(filter) {
    state.currentFilter = filter;
    state.filteredJewelry = filter === 'all' 
        ? state.jewelryData 
        : Object.fromEntries(
            Object.entries(state.jewelryData).filter(([_, jewel]) => jewel.type === filter)
          );
    
    // Update filter buttons
    elements.filterButtons.forEach(btn => {
        btn.classList.toggle('active', btn.dataset.filter === filter);
    });
    
    renderJewelryList();
    updateJewelryCount();
}

// Update jewelry count
function updateJewelryCount() {
    elements.jewelryCount.textContent = Object.keys(state.filteredJewelry).length;
}

// Setup event listeners
function setupEventListeners() {
    // Camera toggle
    elements.cameraToggle.addEventListener('change', (e) => {
        state.cameraActive = e.target.checked;
        elements.captureBtn.disabled = !state.cameraActive;
        if (state.cameraActive) {
            startCamera();
        } else {
            stopCamera();
        }
    });
    
    // Debug mode
    elements.debugMode.addEventListener('change', (e) => {
        state.showDebug = e.target.checked;
    });
    
    // Quality
    elements.quality.addEventListener('change', (e) => {
        state.quality = e.target.value;
        if (state.cameraActive) {
            stopCamera();
            startCamera();
        }
    });
    
    // Mirror mode
    elements.mirrorMode.addEventListener('change', (e) => {
        state.mirror = e.target.checked;
    });
    
    // Sensitivity
    elements.sensitivity.addEventListener('input', (e) => {
        state.sensitivity = parseInt(e.target.value);
        elements.sensitivityValue.textContent = state.sensitivity;
    });
    
    // Filter buttons
    elements.filterButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            filterJewelry(btn.dataset.filter);
        });
    });
    
    // Capture button
    elements.captureBtn.addEventListener('click', capturePhoto);
    
    // Preview buttons
    elements.donePreview.addEventListener('click', () => {
        elements.capturePreview.style.display = 'none';
    });
    
    elements.captureAnother.addEventListener('click', () => {
        elements.capturePreview.style.display = 'none';
        if (!state.cameraActive) {
            elements.cameraToggle.checked = true;
            state.cameraActive = true;
            startCamera();
        }
    });
    
    elements.downloadPreview.addEventListener('click', () => {
        if (state.lastCapturedPhoto) {
            downloadPhoto(state.lastCapturedPhoto);
        }
    });
    
    // Clear all photos
    elements.clearAllPhotos.addEventListener('click', () => {
        if (confirm('Are you sure you want to clear all photos?')) {
            state.capturedPhotos = [];
            saveCapturedPhotos();
            renderPhotoGallery();
        }
    });
}

// Start camera
async function startCamera() {
    try {
        const constraints = {
            video: {
                width: { ideal: state.quality === 'high' ? 1280 : state.quality === 'medium' ? 640 : 480 },
                height: { ideal: state.quality === 'high' ? 720 : state.quality === 'medium' ? 480 : 360 },
                facingMode: 'user'
            }
        };
        
        state.stream = await navigator.mediaDevices.getUserMedia(constraints);
        elements.videoFeed.srcObject = state.stream;
        
        // Reset processing state
        state.processing = false;
        state.frameCount = 0;
        state.startTime = Date.now();
        lastProcessTime = 0;
        frameSkipCounter = 0;
        
        // Wait for video to be ready
        elements.videoFeed.onloadedmetadata = () => {
            // Start processing loop
            processVideoLoop();
        };
    } catch (error) {
        console.error('Error accessing camera:', error);
        alert('Failed to access camera. Please check permissions.');
        elements.cameraToggle.checked = false;
        state.cameraActive = false;
    }
}

// Stop camera
function stopCamera() {
    if (state.stream) {
        state.stream.getTracks().forEach(track => track.stop());
        state.stream = null;
    }
    elements.videoFeed.srcObject = null;
    state.processing = false;
}

// Process video loop
let lastProcessTime = 0;
let frameSkipCounter = 0;
const PROCESS_INTERVAL = 100; // Process every 100ms (10 FPS for processing)
const FRAME_SKIP = 2; // Skip every other frame for processing

async function processVideoLoop() {
    if (!state.cameraActive || !state.stream) {
        return;
    }
    
    const now = Date.now();
    const video = elements.videoFeed;
    const canvas = elements.canvas;
    
    // Only process if video is ready and enough time has passed
    if (video.readyState === video.HAVE_ENOUGH_DATA) {
        // Update canvas size only when video dimensions change
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
        }
        
        // Skip frames to reduce processing load
        frameSkipCounter++;
        if (frameSkipCounter < FRAME_SKIP) {
            requestAnimationFrame(() => processVideoLoop());
            return;
        }
        frameSkipCounter = 0;
        
        // Throttle processing to avoid overwhelming the system
        if (now - lastProcessTime < PROCESS_INTERVAL && state.processing) {
            requestAnimationFrame(() => processVideoLoop());
            return;
        }
        
        if (state.processing) {
            requestAnimationFrame(() => processVideoLoop());
            return;
        }
        
        state.processing = true;
        lastProcessTime = now;
        
        try {
            const ctx = canvas.getContext('2d');
            
            // Process frame if jewelry is selected
            if (state.selectedJewelry) {
                // Create a temporary canvas to capture the frame
                const tempCanvas = document.createElement('canvas');
                tempCanvas.width = video.videoWidth;
                tempCanvas.height = video.videoHeight;
                const tempCtx = tempCanvas.getContext('2d');
                tempCtx.drawImage(video, 0, 0);
                
                // Get frame as base64
                const frameData = tempCanvas.toDataURL('image/jpeg', 0.85);
                
                // Process frame
                const processedFrame = await processFrame(frameData);
                if (processedFrame && processedFrame.frame) {
                    const img = new Image();
                    img.onload = () => {
                        if (state.cameraActive) {
                            ctx.clearRect(0, 0, canvas.width, canvas.height);
                            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                        }
                    };
                    img.onerror = () => {
                        ctx.clearRect(0, 0, canvas.width, canvas.height);
                    };
                    img.src = processedFrame.frame;
                } else {
                    ctx.clearRect(0, 0, canvas.width, canvas.height);
                }
            } else {
                // Clear canvas when no jewelry is selected
                ctx.clearRect(0, 0, canvas.width, canvas.height);
            }
            
            // Update FPS
            state.frameCount++;
            if (state.frameCount % 10 === 0) {
                const elapsed = (Date.now() - state.startTime) / 1000;
                if (elapsed > 0) {
                    state.fps = state.frameCount / elapsed;
                    elements.fps.textContent = state.fps.toFixed(1);
                }
            }
        } catch (error) {
            console.error('Error processing frame:', error);
            const ctx = canvas.getContext('2d');
            ctx.clearRect(0, 0, canvas.width, canvas.height);
        }
        
        state.processing = false;
    }
    
    requestAnimationFrame(() => processVideoLoop());
}

// Process frame with API
async function processFrame(frameData) {
    try {
        const response = await fetch(`${API_BASE}/api/process-frame`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                frame: frameData,
                jewelry_id: state.selectedJewelry,
                sensitivity: state.sensitivity,
                show_debug: state.showDebug,
                mirror: state.mirror
            })
        });
        
        if (!response.ok) {
            throw new Error('Failed to process frame');
        }
        
        const data = await response.json();
        
        // Update detection status
        updateDetectionStatus(data.detection_status);
        
        return data;
    } catch (error) {
        console.error('Error processing frame:', error);
        return null;
    }
}

// Update detection status
function updateDetectionStatus(status) {
    elements.detectionStatus.textContent = status;
    elements.detectionStatus.className = 'status';
    
    if (status.includes('✓')) {
        elements.detectionStatus.classList.add('status-good');
    } else if (status.includes('⚠️')) {
        elements.detectionStatus.classList.add('status-warning');
    } else if (status.includes('Not Found') || status.includes('No')) {
        elements.detectionStatus.classList.add('status-error');
    }
}

// Capture photo
async function capturePhoto() {
    if (!state.cameraActive) {
        return;
    }
    
    try {
        const canvas = elements.canvas;
        const video = elements.videoFeed;
        
        if (video.readyState === video.HAVE_ENOUGH_DATA) {
            // Create a temporary canvas for capture
            const captureCanvas = document.createElement('canvas');
            captureCanvas.width = video.videoWidth;
            captureCanvas.height = video.videoHeight;
            const ctx = captureCanvas.getContext('2d');
            
            // Draw video frame
            ctx.drawImage(video, 0, 0);
            
            // If jewelry is applied, draw the processed canvas on top
            if (state.selectedJewelry && canvas.width > 0) {
                ctx.drawImage(canvas, 0, 0, captureCanvas.width, captureCanvas.height);
            }
            
            const frameData = captureCanvas.toDataURL('image/jpeg', 0.95);
            
            // Send to API for capture
            const response = await fetch(`${API_BASE}/api/capture`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    frame: frameData,
                    jewelry_id: state.selectedJewelry
                })
            });
            
            if (!response.ok) {
                throw new Error('Failed to capture photo');
            }
            
            const photoData = await response.json();
            
            // Add to captured photos
            state.capturedPhotos.push(photoData);
            state.lastCapturedPhoto = photoData;
            saveCapturedPhotos();
            
            // Show preview
            showCapturePreview(photoData);
            renderPhotoGallery();
        }
    } catch (error) {
        console.error('Error capturing photo:', error);
        alert('Failed to capture photo. Please try again.');
    }
}

// Show capture preview
function showCapturePreview(photoData) {
    elements.previewImage.src = photoData.image;
    elements.previewJewelry.textContent = photoData.jewelry;
    elements.previewTimestamp.textContent = photoData.timestamp;
    elements.capturePreview.style.display = 'block';
    elements.capturePreview.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// Download photo
function downloadPhoto(photoData) {
    const link = document.createElement('a');
    link.href = photoData.image;
    link.download = photoData.filename;
    link.click();
}

// Render photo gallery
function renderPhotoGallery() {
    if (state.capturedPhotos.length === 0) {
        elements.photoGallery.style.display = 'none';
        return;
    }
    
    elements.photoGallery.style.display = 'block';
    elements.photoCount.textContent = state.capturedPhotos.length;
    elements.galleryGrid.innerHTML = '';
    
    // Show most recent first
    const reversedPhotos = [...state.capturedPhotos].reverse();
    
    reversedPhotos.forEach((photo, index) => {
        const item = document.createElement('div');
        item.className = 'gallery-item';
        
        item.innerHTML = `
            <img src="${photo.image}" alt="Captured photo">
            <div class="gallery-item-info">
                <h4>${photo.jewelry}</h4>
                <p>🕒 ${photo.timestamp}</p>
            </div>
            <div class="gallery-item-actions">
                <button class="btn btn-primary" onclick="downloadPhoto(${JSON.stringify(photo).replace(/"/g, '&quot;')})">⬇️ Download</button>
                <button class="btn btn-danger" onclick="deletePhoto(${index})">🗑️</button>
            </div>
        `;
        
        elements.galleryGrid.appendChild(item);
    });
}

// Delete photo
function deletePhoto(index) {
    const reversedIndex = state.capturedPhotos.length - 1 - index;
    state.capturedPhotos.splice(reversedIndex, 1);
    saveCapturedPhotos();
    renderPhotoGallery();
}

// Save captured photos to localStorage
function saveCapturedPhotos() {
    try {
        localStorage.setItem('capturedPhotos', JSON.stringify(state.capturedPhotos));
    } catch (error) {
        console.error('Error saving photos:', error);
    }
}

// Load captured photos from localStorage
function loadCapturedPhotos() {
    try {
        const saved = localStorage.getItem('capturedPhotos');
        if (saved) {
            state.capturedPhotos = JSON.parse(saved);
            renderPhotoGallery();
        }
    } catch (error) {
        console.error('Error loading photos:', error);
    }
}

// Make functions globally available for inline handlers
window.downloadPhoto = downloadPhoto;
window.deletePhoto = deletePhoto;

// Initialize on load
document.addEventListener('DOMContentLoaded', init);

