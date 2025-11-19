import streamlit as st
import cv2
import numpy as np
import json
import os
from pathlib import Path
from datetime import datetime
import time
import io
from PIL import Image

# Page config
st.set_page_config(
    page_title="AR Jewelry Try-On ",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .stButton>button {
        width: 100%;
        border-radius: 20px;
        height: 3rem;
        font-size: 1.1rem;
        font-weight: bold;
        transition: all 0.3s;
    }
    .filter-button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    .jewelry-item {
        padding: 10px;
        border-radius: 15px;
        margin: 5px 0;
        cursor: pointer;
        transition: all 0.3s;
        border: 2px solid #e0e0e0;
    }
    .jewelry-item:hover {
        transform: scale(1.05);
        border-color: #667eea;
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.3);
    }
    .status-good {
        color: #00aa00;
        font-weight: bold;
    }
    .status-warning {
        color: #ff8800;
        font-weight: bold;
    }
    .status-error {
        color: #ff0000;
        font-weight: bold;
    }
    .capture-preview {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 20px;
        border-radius: 15px;
        border: 3px solid #667eea;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
        animation: slideIn 0.3s ease-out;
    }
    @keyframes slideIn {
        from {
            transform: translateY(-20px);
            opacity: 0;
        }
        to {
            transform: translateY(0);
            opacity: 1;
        }
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'selected_jewelry' not in st.session_state:
    st.session_state.selected_jewelry = None
if 'detection_mode' not in st.session_state:
    st.session_state.detection_mode = 'auto'
if 'sensitivity' not in st.session_state:
    st.session_state.sensitivity = 50
if 'show_debug' not in st.session_state:
    st.session_state.show_debug = False
if 'fps' not in st.session_state:
    st.session_state.fps = 0
if 'detection_quality' not in st.session_state:
    st.session_state.detection_quality = "Unknown"
if 'frame_counter' not in st.session_state:
    st.session_state.frame_counter = 0
if 'last_detection' not in st.session_state:
    st.session_state.last_detection = None
if 'captured_photos' not in st.session_state:
    st.session_state.captured_photos = []
if 'current_frame' not in st.session_state:
    st.session_state.current_frame = None
if 'capture_requested' not in st.session_state:
    st.session_state.capture_requested = False
if 'show_capture_preview' not in st.session_state:
    st.session_state.show_capture_preview = False
if 'last_captured_photo' not in st.session_state:
    st.session_state.last_captured_photo = None

BASE_DIR = Path(__file__).resolve().parent

#############################   Helper functions   ############################

@st.cache_resource
def load_cascade_classifiers():
    """Load and cache detection models."""
    cascades = {}
    try:
        model_path = os.path.join(str(BASE_DIR), "assets/model")
        cascades['face'] = cv2.CascadeClassifier(os.path.join(model_path, "haarcascade_frontalface_default.xml"))
        cascades['eye'] = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        
        # Load hand detection models
        hand_path = os.path.join(model_path, "haarcascade_hand.xml")
        palm_path = os.path.join(model_path, "haarcascade_palm.xml")
        fist_path = os.path.join(model_path, "haarcascade_fist.xml")
        
        if os.path.exists(hand_path):
            cascades['hand'] = cv2.CascadeClassifier(hand_path)
        if os.path.exists(palm_path):
            cascades['palm'] = cv2.CascadeClassifier(palm_path)
        if os.path.exists(fist_path):
            cascades['fist'] = cv2.CascadeClassifier(fist_path)
            
    except Exception as e:
        st.error(f"Error loading detection models: {e}")
    return cascades


@st.cache_data
def load_jewellery_data():
    """Load and cache jewelry configuration."""
    jewellery_path = os.path.join(str(BASE_DIR), "assets/configs/jewellery.json")
    try:
        with open(jewellery_path, 'r') as f:
            data = json.load(f)
        return data
    except Exception as e:
        st.error(f"Error loading jewelry config: {e}")
        return {}


def load_jewelry_image(jewel_config):
    """Load jewelry image."""
    img_path = os.path.join(str(BASE_DIR), jewel_config["path"].replace("\\", "/"))
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    return img


def cascade_hand_detection(frame, face_region, cascades):
    """
    Hand detection using Haar Cascade classifiers.
    Fast and efficient alternative to color-based detection.
    """
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    hands = []
    
    # Try multiple hand classifiers for better detection
    hand_classifiers = []
    if 'hand' in cascades and cascades['hand'] is not None:
        hand_classifiers.append(('hand', cascades['hand']))
    if 'palm' in cascades and cascades['palm'] is not None:
        hand_classifiers.append(('palm', cascades['palm']))
    if 'fist' in cascades and cascades['fist'] is not None:
        hand_classifiers.append(('fist', cascades['fist']))
    
    # Detect hands using all available classifiers
    all_detections = []
    for name, classifier in hand_classifiers:
        detections = classifier.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(60, 60),
            maxSize=(300, 300)
        )
        
        for (x, y, w, h) in detections:
            # Filter out detections that overlap with face
            if face_region is not None:
                face_x, face_y, face_w, face_h = face_region
                # Check if hand overlaps significantly with face
                if not (x < face_x + face_w and x + w > face_x and 
                       y < face_y + face_h and y + h > face_y):
                    all_detections.append({
                        'bbox': (x, y, w, h),
                        'area': w * h,
                        'center': (x + w // 2, y + h // 2),
                        'type': name
                    })
            else:
                all_detections.append({
                    'bbox': (x, y, w, h),
                    'area': w * h,
                    'center': (x + w // 2, y + h // 2),
                    'type': name
                })
    
    # Remove overlapping detections (keep the larger one)
    filtered_detections = []
    for i, det1 in enumerate(all_detections):
        is_duplicate = False
        x1, y1, w1, h1 = det1['bbox']
        
        for j, det2 in enumerate(filtered_detections):
            x2, y2, w2, h2 = det2['bbox']
            
            # Check overlap
            overlap_x = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            overlap_y = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
            overlap_area = overlap_x * overlap_y
            
            # If overlap is > 50%, it's a duplicate
            if overlap_area > min(det1['area'], det2['area']) * 0.5:
                is_duplicate = True
                break
        
        if not is_duplicate:
            filtered_detections.append(det1)
    
    # Sort by area and return top 2
    filtered_detections = sorted(filtered_detections, key=lambda d: d['area'], reverse=True)[:2]
    
    return filtered_detections, None


def advanced_hand_detection(frame, face_region=None, sensitivity=50):
    """
    Improved hand detection with better skin color detection.
    Works with various skin tones and lighting conditions.
    """
    height, width = frame.shape[:2]
    
    # Convert to multiple color spaces
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    
    # Broader skin color ranges to handle different skin tones
    # HSV - wider range for better detection
    lower_hsv = np.array([0, 15, 20], dtype=np.uint8)
    upper_hsv = np.array([25, 180, 255], dtype=np.uint8)
    mask_hsv = cv2.inRange(hsv, lower_hsv, upper_hsv)
    
    # YCrCb - works better in varied lighting
    lower_ycrcb = np.array([0, 130, 70], dtype=np.uint8)
    upper_ycrcb = np.array([255, 180, 130], dtype=np.uint8)
    mask_ycrcb = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)
    
    # Also try RGB skin detection
    b, g, r = cv2.split(frame)
    mask_rgb = cv2.inRange(frame, 
                           np.array([0, 50, 80], dtype=np.uint8),  # Lower BGR
                           np.array([130, 180, 255], dtype=np.uint8))  # Upper BGR
    
    # Combine all masks for robust detection
    mask = cv2.bitwise_or(mask_hsv, mask_ycrcb)
    mask = cv2.bitwise_or(mask, mask_rgb)
    
    # Exclude face region
    if face_region is not None:
        face_x, face_y, face_w, face_h = face_region
        margin_x = int(face_w * 0.6)
        margin_y = int(face_h * 0.6)
        cv2.rectangle(mask, 
                     (max(0, face_x - margin_x), max(0, face_y - margin_y)),
                     (min(width, face_x + face_w + margin_x), 
                      min(height, face_y + face_h + margin_y * 2)),
                     0, -1)
    
    # Apply morphological operations to clean up mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.dilate(mask, kernel, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    hands = []
    # More lenient area thresholds for better detection
    min_area = 1500  # Lower minimum to catch smaller hands
    max_area = 300000  # Higher maximum
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # More lenient area filter
        if min_area < area < max_area:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Skip very small regions
            if w < 25 or h < 25:
                continue
            
            aspect_ratio = float(w) / h if h > 0 else 0
            
            # More lenient position filter - allow hands in upper frame too
            if y > height * 0.05:
                # Calculate convexity
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                solidity = area / hull_area if hull_area > 0 else 0
                
                # Much more lenient solidity threshold
                if solidity > 0.15:
                    # Calculate center
                    cx = x + w // 2
                    cy = y + h // 2
                    
                    hands.append({
                        'bbox': (x, y, w, h),
                        'area': area,
                        'solidity': solidity,
                        'center': (cx, cy),
                        'contour': contour
                    })
    
    # Sort by area and return top 2
    hands = sorted(hands, key=lambda h: h['area'], reverse=True)[:2]
    
    return hands, mask


def apply_jewelry_enhanced(frame, jewelry_img, jewel_config, jewelry_type, cascades, sensitivity):
    """
    Enhanced jewelry application with better overlay and detection feedback.
    """
    if jewelry_img is None:
        return frame, "No Image"
    
    frame_height, frame_width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect face
    faces = cascades['face'].detectMultiScale(
        gray,
        scaleFactor=1.05,  # More sensitive
        minNeighbors=3,
        minSize=(int(frame_width * 0.15), int(frame_height * 0.15))
    )
    
    detection_status = "No Detection"
    
    if jewelry_type == 'necklace':
        if len(faces) > 0:
            x, y, w, h = faces[0]
            detection_status = "Face Detected ✓"
            
            # Apply necklace
            mx, my = jewel_config.get('x', 0), jewel_config.get('y', 0)
            dw, dh = jewel_config.get('dw', 1), jewel_config.get('dh', 1)
            
            nw, nh = int(w * dw), int(w * dh)
            nx, ny = x + mx, y + h + my
            
            if jewelry_img.shape[2] == 4:
                resized = cv2.resize(jewelry_img, (nw, nh))
                for i in range(resized.shape[0]):
                    for j in range(resized.shape[1]):
                        if resized[i, j][3] > 50:
                            py, px = ny + i, nx + j
                            if 0 <= py < frame_height and 0 <= px < frame_width:
                                alpha = resized[i, j][3] / 255.0
                                frame[py, px] = (alpha * resized[i, j, :3] + 
                                               (1 - alpha) * frame[py, px]).astype(np.uint8)
        else:
            detection_status = "Face Not Found"
    
    elif jewelry_type == 'earring':
        if len(faces) > 0:
            face_x, face_y, face_w, face_h = faces[0]
            roi_gray = gray[face_y:face_y+face_h, face_x:face_x+face_w]
            
            # Enhanced eye detection with better parameters
            eyes = cascades['eye'].detectMultiScale(
                roi_gray, 
                scaleFactor=1.05, 
                minNeighbors=3,
                minSize=(int(face_w * 0.12), int(face_h * 0.12)),
                maxSize=(int(face_w * 0.35), int(face_h * 0.35))
            )
            
            mx, my = jewel_config.get('x', 0), jewel_config.get('y', 0)
            dw, dh = jewel_config.get('dw', 1), jewel_config.get('dh', 1)
            
            if len(eyes) >= 2:
                detection_status = "Ears Detected (via eyes) ✓"
                eyes = sorted(eyes, key=lambda e: e[0])
                
                # Get left and right eyes
                left_eye = eyes[0]
                right_eye = eyes[-1]
                
                # Enhanced earring sizing - larger and more visible
                earring_scale = 0.22  # Increased from 0.18
                ew = int(face_w * earring_scale * dw)
                eh = int(face_w * earring_scale * 1.3 * dh)  # Make taller
                
                if jewelry_img.shape[2] == 4:
                    resized = cv2.resize(jewelry_img, (ew, eh))
                    
                    # Calculate ear positions more accurately
                    ex1, ey1, ew1, eh1 = left_eye
                    ex2, ey2, ew2, eh2 = right_eye
                    
                    # Average eye level
                    eye_level = (ey1 + ey2) // 2
                    
                    # Left ear: outside left eye, at eye level
                    lx = face_x + ex1 - int(ew1 * 0.7) + mx
                    ly = face_y + eye_level + int(eh1 * 0.5) + my
                    
                    # Right ear: outside right eye, at eye level
                    rx = face_x + ex2 + ew2 - int(ew2 * 0.3) + mx
                    ry = face_y + eye_level + int(eh2 * 0.5) + my
                    
                    # Apply to both ears
                    for idx, (pos_x, pos_y) in enumerate([(lx, ly), (rx, ry)]):
                        earring = resized.copy()
                        
                        # Mirror right earring for symmetry
                        if idx == 1:  # Right ear
                            earring = cv2.flip(earring, 1)
                        
                        for i in range(earring.shape[0]):
                            for j in range(earring.shape[1]):
                                if earring[i, j][3] > 50:
                                    py, px = pos_y + i, pos_x + j
                                    if 0 <= py < frame_height and 0 <= px < frame_width:
                                        alpha = earring[i, j][3] / 255.0
                                        frame[py, px] = (alpha * earring[i, j, :3] + 
                                                       (1 - alpha) * frame[py, px]).astype(np.uint8)
            elif len(eyes) == 1:
                # If only one eye detected, estimate both ear positions from face
                detection_status = "Single Eye - Estimating Ears ⚠️"
                
                eye = eyes[0]
                ex, ey, ew_eye, eh_eye = eye
                
                # Estimate ear positions from face geometry
                earring_scale = 0.22
                ew = int(face_w * earring_scale * dw)
                eh = int(face_w * earring_scale * 1.3 * dh)
                
                # Left ear
                lx = face_x + mx - int(face_w * 0.05)
                ly = face_y + int(face_h * 0.35) + my
                
                # Right ear
                rx = face_x + face_w + mx - int(face_w * 0.15)
                ry = face_y + int(face_h * 0.35) + my
                
                if jewelry_img.shape[2] == 4:
                    resized = cv2.resize(jewelry_img, (ew, eh))
                    
                    for idx, (pos_x, pos_y) in enumerate([(lx, ly), (rx, ry)]):
                        earring = resized.copy()
                        if idx == 1:
                            earring = cv2.flip(earring, 1)
                        
                        for i in range(earring.shape[0]):
                            for j in range(earring.shape[1]):
                                if earring[i, j][3] > 50:
                                    py, px = pos_y + i, pos_x + j
                                    if 0 <= py < frame_height and 0 <= px < frame_width:
                                        alpha = earring[i, j][3] / 255.0
                                        frame[py, px] = (alpha * earring[i, j, :3] + 
                                                       (1 - alpha) * frame[py, px]).astype(np.uint8)
            else:
                # No eyes detected - estimate from face geometry
                detection_status = "Estimating Ears from Face ⚠️"
                
                earring_scale = 0.22
                ew = int(face_w * earring_scale * dw)
                eh = int(face_w * earring_scale * 1.3 * dh)
                
                # Estimate ear positions
                ear_height = int(face_h * 0.35)
                
                # Left ear
                lx = face_x + mx - int(face_w * 0.05)
                ly = face_y + ear_height + my
                
                # Right ear
                rx = face_x + face_w + mx - int(face_w * 0.15)
                ry = face_y + ear_height + my
                
                if jewelry_img.shape[2] == 4:
                    resized = cv2.resize(jewelry_img, (ew, eh))
                    
                    for idx, (pos_x, pos_y) in enumerate([(lx, ly), (rx, ry)]):
                        earring = resized.copy()
                        if idx == 1:
                            earring = cv2.flip(earring, 1)
                        
                        for i in range(earring.shape[0]):
                            for j in range(earring.shape[1]):
                                if earring[i, j][3] > 50:
                                    py, px = pos_y + i, pos_x + j
                                    if 0 <= py < frame_height and 0 <= px < frame_width:
                                        alpha = earring[i, j][3] / 255.0
                                        frame[py, px] = (alpha * earring[i, j, :3] + 
                                                       (1 - alpha) * frame[py, px]).astype(np.uint8)
        else:
            detection_status = "Face Not Found"
    
    elif jewelry_type == 'nose':
        if len(faces) > 0:
            x, y, w, h = faces[0]
            detection_status = "Face Detected ✓"
            
            mx, my = jewel_config.get('x', 0), jewel_config.get('y', 0)
            dw, dh = jewel_config.get('dw', 1), jewel_config.get('dh', 1)
            
            # Increased nose piece scale for better visibility
            nw, nh = int(w * 0.13 * dw), int(w * 0.13 * dh)  # Increased from 0.08 to 0.13 (60% bigger)
            nx = x + int(w * 0.5) - nw // 2 + mx
            ny = y + int(h * 0.55) + my
            
            if jewelry_img.shape[2] == 4:
                resized = cv2.resize(jewelry_img, (nw, nh))
                for i in range(resized.shape[0]):
                    for j in range(resized.shape[1]):
                        if resized[i, j][3] > 50:
                            py, px = ny + i, nx + j
                            if 0 <= py < frame_height and 0 <= px < frame_width:
                                alpha = resized[i, j][3] / 255.0
                                frame[py, px] = (alpha * resized[i, j, :3] + 
                                               (1 - alpha) * frame[py, px]).astype(np.uint8)
        else:
            detection_status = "Face Not Found"
    
    elif jewelry_type == 'ring':
        hands = []
        hand_mask = None
        face_region = faces[0] if len(faces) > 0 else None
        
        # Method 1: Try Haar Cascade hand detection (fast and accurate)
        hands, _ = cascade_hand_detection(frame, face_region, cascades)
        if hands:
            detection_status = f"Cascade: {len(hands)} Hand(s) ✓"
        
        # Method 2: Fallback to color-based detection if cascade failed
        if not hands:
            hands, hand_mask = advanced_hand_detection(frame, face_region, sensitivity)
            detection_status = f"Color: {len(hands)} Hand(s)" if hands else "No Hand Detected"
        
        # Show debug visualization
        if st.session_state.show_debug:
            if hand_mask is not None:
                # Show OpenCV mask
                mask_small = cv2.resize(hand_mask, (frame_width // 3, frame_height // 3))
                mask_colored = cv2.applyColorMap(mask_small, cv2.COLORMAP_JET)
                cv2.rectangle(mask_colored, (0, 0), (mask_colored.shape[1]-1, mask_colored.shape[0]-1), 
                             (0, 255, 0), 3)
                frame[10:10+mask_small.shape[0], 10:10+mask_small.shape[1]] = mask_colored
            
            # Show detection stats
            if hands:
                if hands[0].get('type'):
                    method = f"Cascade ({hands[0]['type']})"
                    color = (0, 255, 0)  # Green
                else:
                    method = "Color"
                    color = (0, 255, 255)  # Yellow
            else:
                method = "No hands"
                color = (0, 0, 255)  # Red
                
            cv2.putText(frame, f"{method}: {len(hands)}", 
                       (20, frame_height - 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Apply ring jewelry
        if len(hands) > 0:
            mx, my = jewel_config.get('x', 0), jewel_config.get('y', 0)
            dw, dh = jewel_config.get('dw', 1), jewel_config.get('dh', 1)
            
            for hand in hands:
                hand_x, hand_y, hand_w, hand_h = hand['bbox']
                
                # Position ring on hand - use center-based positioning
                is_right_hand = hand['center'][0] < frame_width // 2
                finger_offset = 0.52 if is_right_hand else 0.48
                
                # Significantly increased ring scale for clear visibility on finger
                ring_scale = 0.28  # Increased to 0.28 for MUCH larger, clearly visible ring
                ring_w = int(hand_w * ring_scale * dw)
                ring_h = int(hand_h * ring_scale * 1.0 * dh)  # Proportional height for realistic ring
                ring_x = hand_x + int(hand_w * finger_offset) - ring_w // 2 + mx
                ring_y = hand_y + int(hand_h * 0.28) + my  # Fine-tuned position for middle of finger
                
                # Apply ring with alpha blending
                if jewelry_img.shape[2] == 4:
                    resized = cv2.resize(jewelry_img, (ring_w, ring_h))
                    
                    for i in range(resized.shape[0]):
                        for j in range(resized.shape[1]):
                            if resized[i, j][3] > 50:
                                py, px = ring_y + i, ring_x + j
                                if 0 <= py < frame_height and 0 <= px < frame_width:
                                    alpha = resized[i, j][3] / 255.0
                                    frame[py, px] = (alpha * resized[i, j, :3] + 
                                                   (1 - alpha) * frame[py, px]).astype(np.uint8)
                
                # Debug visualization
                if st.session_state.show_debug:
                    # Draw hand box (green for cascade, magenta for color)
                    box_color = (0, 255, 0) if hand.get('type') else (255, 0, 255)
                    cv2.rectangle(frame, (hand_x, hand_y), (hand_x + hand_w, hand_y + hand_h), box_color, 2)
                    
                    # Draw ring position
                    cv2.circle(frame, (ring_x + ring_w // 2, ring_y + ring_h // 2), 
                             5, (0, 255, 255), -1)
        else:
            # Show helpful guide
            cv2.putText(frame, "Raise hand with fingers UP", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, "Keep away from face", (20, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    
    return frame, detection_status


#############################   Main App   ############################

def main():
    st.markdown('<h1 class="main-header">💎 AR Jewelry Try-On - Enhanced 💎</h1>', unsafe_allow_html=True)
    
    # Load data
    jewellery_config = load_jewellery_data()
    cascades = load_cascade_classifiers()
    
    if not jewellery_config:
        st.error("❌ Failed to load jewelry data!")
        return
    
    # Top controls
    col_top1, col_top2, col_top3, col_top4 = st.columns([1, 1, 1, 1])
    
    with col_top1:
        camera_active = st.checkbox("📹 Camera Active", value=False, key="cam_toggle")
    
    with col_top2:
        st.session_state.show_debug = st.checkbox("🔍 Debug Mode", value=st.session_state.show_debug)
    
    with col_top3:
        quality = st.select_slider("Quality", options=["Low", "Medium", "High"], value="Medium")
    
    with col_top4:
        mirror = st.checkbox("🪞 Mirror Mode", value=True)
    
    # Sidebar
    with st.sidebar:
        st.header("🎨 Controls")
        
        # Sensitivity slider
        st.subheader("⚙️ Detection Settings")
        st.session_state.sensitivity = st.slider(
            "Hand Detection Sensitivity",
            min_value=10,
            max_value=100,
            value=50,
            help="Higher = more sensitive (may detect more false positives)"
        )
        
        st.divider()
        
        # Filter buttons
        st.subheader("🔍 Filter by Type")
        
        filter_cols = st.columns(2)
        with filter_cols[0]:
            if st.button("🌟 All", use_container_width=True):
                st.session_state.jewelry_filter = 'all'
            if st.button("💍 Rings", use_container_width=True):
                st.session_state.jewelry_filter = 'ring'
        
        with filter_cols[1]:
            if st.button("📿 Necklaces", use_container_width=True):
                st.session_state.jewelry_filter = 'necklace'
            if st.button("👂 Earrings", use_container_width=True):
                st.session_state.jewelry_filter = 'earring'
        
        if st.button("👃 Nose Pins", use_container_width=True):
            st.session_state.jewelry_filter = 'nose'
        
        st.divider()
        
        # Jewelry selection
        jewelry_filter = getattr(st.session_state, 'jewelry_filter', 'all')
        filtered = {k: v for k, v in jewellery_config.items() 
                   if jewelry_filter == 'all' or v.get('type') == jewelry_filter}
        
        st.subheader(f"💎 Items ({len(filtered)})")
        
        for key, jewel in filtered.items():
            col1, col2 = st.columns([1, 3])
            with col1:
                # Show jewelry thumbnail
                jewel_img = load_jewelry_image(jewel)
                if jewel_img is not None:
                    # Create small thumbnail
                    thumbnail = cv2.resize(jewel_img, (60, 60))
                    if thumbnail.shape[2] == 4:
                        thumbnail = cv2.cvtColor(thumbnail, cv2.COLOR_BGRA2RGBA)
                    else:
                        thumbnail = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2RGB)
                    st.image(thumbnail, use_container_width=True)
                else:
                    # Fallback to emoji if image not loaded
                    emoji = {"necklace": "📿", "earring": "👂", "nose": "👃", "ring": "💍"}.get(jewel.get('type'), "💎")
                    st.markdown(f"## {emoji}")
            
            with col2:
                if st.button(jewel.get('name', key), key=f"jewel_{key}", use_container_width=True):
                    st.session_state.selected_jewelry = key
                    st.rerun()
        
        st.divider()
        
        # Show selected jewelry preview
        if st.session_state.selected_jewelry:
            st.subheader("✨ Currently Selected")
            selected_jewel = jewellery_config[st.session_state.selected_jewelry]
            
            # Load and display the jewelry image
            jewel_img = load_jewelry_image(selected_jewel)
            if jewel_img is not None:
                # Convert to RGB for display
                if jewel_img.shape[2] == 4:
                    # Has alpha channel
                    display_img = cv2.cvtColor(jewel_img, cv2.COLOR_BGRA2RGBA)
                else:
                    display_img = cv2.cvtColor(jewel_img, cv2.COLOR_BGR2RGB)
                
                st.image(display_img, caption=selected_jewel.get('name', 'Selected Item'), use_container_width=True)
            
            st.markdown(f"**Type:** {selected_jewel.get('type', 'jewelry').title()}")
        
        st.divider()
        
        # Stats
        st.subheader("📊 Performance")
        st.metric("FPS", f"{st.session_state.fps:.1f}")
        
        status_color = "status-good" if "✓" in st.session_state.detection_quality else "status-warning"
        st.markdown(f'<p class="{status_color}">{st.session_state.detection_quality}</p>', 
                   unsafe_allow_html=True)
    
    # Immediate Preview of Last Captured Photo (BEFORE camera feed)
    if st.session_state.show_capture_preview and st.session_state.last_captured_photo:
        with st.container():
            st.markdown('<div class="capture-preview">', unsafe_allow_html=True)
            st.success("✅ Photo Captured Successfully!")
            st.markdown("### 🎉 Your photo is ready!")
            
            col_preview1, col_preview2 = st.columns([2, 1])
            
            with col_preview1:
                st.subheader("📸 Your Captured Photo")
                photo = st.session_state.last_captured_photo
                st.image(photo['image'], use_container_width=True, caption=f"{photo['jewelry']}")
            
            with col_preview2:
                st.subheader("📥 Download Options")
                st.write(f"**Jewelry:** {photo['jewelry']}")
                st.write(f"**Time:** {photo['timestamp']}")
                
                # Convert image to bytes for download
                pil_img = Image.fromarray(photo['image'])
                buf = io.BytesIO()
                pil_img.save(buf, format='JPEG', quality=95)
                byte_im = buf.getvalue()
                
                # Large download button
                st.download_button(
                    label="⬇️ Download Photo",
                    data=byte_im,
                    file_name=photo['filename'],
                    mime="image/jpeg",
                    use_container_width=True,
                    type="primary"
                )
                
                st.write("")
                st.write("")
                
                if st.button("✅ Done - Hide Preview", use_container_width=True):
                    st.session_state.show_capture_preview = False
                    st.rerun()
                
                if st.button("📸 Capture Another", use_container_width=True, type="secondary"):
                    st.session_state.show_capture_preview = False
                    st.session_state.capture_requested = True
                    st.rerun()
                
                st.info("💡 All photos are saved in the gallery below")
            
            st.markdown('</div>', unsafe_allow_html=True)
            st.divider()
    
    # Main content - Full width camera
    col_feed1, col_feed2 = st.columns([3, 1])
    
    with col_feed1:
        st.subheader("📸 Live Feed")
    
    with col_feed2:
        if st.button("📷 Capture Photo", use_container_width=True, disabled=not camera_active):
            st.session_state.capture_requested = True
    
    # Show selected jewelry
    if st.session_state.selected_jewelry:
        jewel = jewellery_config[st.session_state.selected_jewelry]
        st.success(f"✨ Trying: **{jewel.get('name')}** ({jewel.get('type')})")
    else:
        st.info("👈 Select jewelry from sidebar")
    
    # Camera feed - Full width
    stframe = st.empty()
    
    if camera_active:
        cap = cv2.VideoCapture(0)
        
        # Optimize camera settings for better performance
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer to minimize lag
        cap.set(cv2.CAP_PROP_FPS, 30)  # Set target FPS
        
        # Set resolution based on quality
        if quality == "High":
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            detection_scale = 0.5  # Process at 50% size for detection
        elif quality == "Medium":
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            detection_scale = 0.75  # Process at 75% size
        else:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
            detection_scale = 1.0  # Process at full size
        
        frame_count = 0
        start_time = time.time()
        skip_frames = 2 if quality == "High" else 1  # Skip frames on high quality
        
        while camera_active and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            st.session_state.frame_counter += 1
            
            # Mirror mode
            if mirror:
                frame = cv2.flip(frame, 1)
            
            # Apply jewelry with optimization
            if st.session_state.selected_jewelry:
                # Only process every Nth frame for detection
                if frame_count % skip_frames == 0:
                    jewel_config = jewellery_config[st.session_state.selected_jewelry]
                    jewelry_img = load_jewelry_image(jewel_config)
                    jewelry_type = jewel_config.get('type', 'necklace')
                    
                    # Downscale for detection if needed
                    if detection_scale < 1.0:
                        detection_frame = cv2.resize(frame, None, fx=detection_scale, fy=detection_scale)
                        processed_frame, status = apply_jewelry_enhanced(
                            detection_frame, jewelry_img, jewel_config, jewelry_type,
                            cascades, st.session_state.sensitivity
                        )
                        # Upscale result back
                        frame = cv2.resize(processed_frame, (frame.shape[1], frame.shape[0]))
                    else:
                        frame, status = apply_jewelry_enhanced(
                            frame, jewelry_img, jewel_config, jewelry_type,
                            cascades, st.session_state.sensitivity
                        )
                    
                    st.session_state.detection_quality = status
                    st.session_state.last_detection = (frame.copy(), status)
                elif st.session_state.last_detection:
                    # Use cached result for skipped frames (faster)
                    frame, _ = st.session_state.last_detection
                    frame = frame.copy()
            
            # Calculate FPS (only every 10 frames)
            if frame_count % 10 == 0:
                elapsed = time.time() - start_time
                st.session_state.fps = frame_count / elapsed if elapsed > 0 else 0
            
            # Convert and display
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Store current frame
            st.session_state.current_frame = frame_rgb.copy()
            
            # Check if capture was requested
            if st.session_state.capture_requested:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                jewelry_name = "NoJewelry"
                if st.session_state.selected_jewelry:
                    jewelry_name = jewellery_config[st.session_state.selected_jewelry].get('name', 'Jewelry').replace(' ', '_')
                
                photo_data = {
                    'image': frame_rgb.copy(),
                    'timestamp': timestamp,
                    'jewelry': jewelry_name,
                    'filename': f"jewelry_tryon_{jewelry_name}_{timestamp}.jpg"
                }
                st.session_state.captured_photos.append(photo_data)
                st.session_state.last_captured_photo = photo_data
                st.session_state.show_capture_preview = True
                st.session_state.capture_requested = False
                st.toast(f"📸 Photo captured! Scroll up to see and download.", icon="✅")
            
            stframe.image(frame_rgb, channels="RGB", use_container_width=True)
            
            # Check if camera still active
            camera_active = st.session_state.get('cam_toggle', False)
        
        cap.release()
    
    # Photo Gallery Section
    if st.session_state.captured_photos:
        st.divider()
        st.subheader(f"📸 All Captured Photos ({len(st.session_state.captured_photos)})")
        
        # Clear all button
        col_clear1, col_clear2 = st.columns([3, 1])
        with col_clear2:
            if st.button("🗑️ Clear All Photos", use_container_width=True):
                st.session_state.captured_photos = []
                st.rerun()
        
        # Display photos in a grid
        num_cols = 3
        photos = st.session_state.captured_photos[::-1]  # Most recent first
        
        for i in range(0, len(photos), num_cols):
            cols = st.columns(num_cols)
            for j, col in enumerate(cols):
                idx = i + j
                if idx < len(photos):
                    photo = photos[idx]
                    with col:
                        st.image(photo['image'], use_container_width=True)
                        st.caption(f"**{photo['jewelry']}**")
                        st.caption(f"🕒 {photo['timestamp']}")
                        
                        # Convert image to bytes for download
                        # Convert numpy array to PIL Image
                        pil_img = Image.fromarray(photo['image'])
                        
                        # Save to bytes buffer
                        buf = io.BytesIO()
                        pil_img.save(buf, format='JPEG', quality=95)
                        byte_im = buf.getvalue()
                        
                        # Download button
                        st.download_button(
                            label="⬇️ Download",
                            data=byte_im,
                            file_name=photo['filename'],
                            mime="image/jpeg",
                            use_container_width=True,
                            key=f"download_{photo['timestamp']}"
                        )
                        
                        # Delete individual photo
                        if st.button("🗑️", key=f"delete_{photo['timestamp']}", use_container_width=True):
                            st.session_state.captured_photos.remove(photo)
                            st.rerun()


if __name__ == "__main__":
    if 'jewelry_filter' not in st.session_state:
        st.session_state.jewelry_filter = 'all'
    if 'cam_toggle' not in st.session_state:
        st.session_state.cam_toggle = False
    
    main()

