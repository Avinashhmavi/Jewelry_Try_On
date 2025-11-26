from flask import Flask, request, jsonify, send_from_directory, send_file
from flask_cors import CORS
import cv2
import numpy as np
import json
import os
from pathlib import Path
from datetime import datetime
import base64
import io
from PIL import Image

app = Flask(__name__, static_folder='static', static_url_path='/static')
CORS(app)

BASE_DIR = Path(__file__).resolve().parent

# Global cache for cascade classifiers
cascades_cache = None
jewellery_config_cache = None

def load_cascade_classifiers():
    """Load and cache detection models."""
    global cascades_cache
    if cascades_cache is not None:
        return cascades_cache
    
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
        print(f"Error loading detection models: {e}")
    cascades_cache = cascades
    return cascades


def load_jewellery_data():
    """Load and cache jewelry configuration."""
    global jewellery_config_cache
    if jewellery_config_cache is not None:
        return jewellery_config_cache
    
    jewellery_path = os.path.join(str(BASE_DIR), "assets/configs/jewellery.json")
    try:
        with open(jewellery_path, 'r') as f:
            data = json.load(f)
        jewellery_config_cache = data
        return data
    except Exception as e:
        print(f"Error loading jewelry config: {e}")
        return {}


def load_jewelry_image(jewel_config):
    """Load jewelry image."""
    img_path = os.path.join(str(BASE_DIR), jewel_config["path"].replace("\\", "/"))
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    return img


def cascade_hand_detection(frame, face_region, cascades):
    """Hand detection using Haar Cascade classifiers."""
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    hands = []
    hand_classifiers = []
    if 'hand' in cascades and cascades['hand'] is not None:
        hand_classifiers.append(('hand', cascades['hand']))
    if 'palm' in cascades and cascades['palm'] is not None:
        hand_classifiers.append(('palm', cascades['palm']))
    if 'fist' in cascades and cascades['fist'] is not None:
        hand_classifiers.append(('fist', cascades['fist']))
    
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
            if face_region is not None:
                face_x, face_y, face_w, face_h = face_region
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
    
    filtered_detections = []
    for i, det1 in enumerate(all_detections):
        is_duplicate = False
        x1, y1, w1, h1 = det1['bbox']
        
        for j, det2 in enumerate(filtered_detections):
            x2, y2, w2, h2 = det2['bbox']
            overlap_x = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            overlap_y = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
            overlap_area = overlap_x * overlap_y
            
            if overlap_area > min(det1['area'], det2['area']) * 0.5:
                is_duplicate = True
                break
        
        if not is_duplicate:
            filtered_detections.append(det1)
    
    filtered_detections = sorted(filtered_detections, key=lambda d: d['area'], reverse=True)[:2]
    return filtered_detections, None


def advanced_hand_detection(frame, face_region=None, sensitivity=50):
    """Improved hand detection with better skin color detection."""
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    
    lower_hsv = np.array([0, 15, 20], dtype=np.uint8)
    upper_hsv = np.array([25, 180, 255], dtype=np.uint8)
    mask_hsv = cv2.inRange(hsv, lower_hsv, upper_hsv)
    
    lower_ycrcb = np.array([0, 130, 70], dtype=np.uint8)
    upper_ycrcb = np.array([255, 180, 130], dtype=np.uint8)
    mask_ycrcb = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)
    
    mask_rgb = cv2.inRange(frame, 
                           np.array([0, 50, 80], dtype=np.uint8),
                           np.array([130, 180, 255], dtype=np.uint8))
    
    mask = cv2.bitwise_or(mask_hsv, mask_ycrcb)
    mask = cv2.bitwise_or(mask, mask_rgb)
    
    if face_region is not None:
        face_x, face_y, face_w, face_h = face_region
        margin_x = int(face_w * 0.6)
        margin_y = int(face_h * 0.6)
        cv2.rectangle(mask, 
                     (max(0, face_x - margin_x), max(0, face_y - margin_y)),
                     (min(width, face_x + face_w + margin_x), 
                      min(height, face_y + face_h + margin_y * 2)),
                     0, -1)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.dilate(mask, kernel, iterations=1)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    hands = []
    min_area = 1500
    max_area = 300000
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area < area < max_area:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 25 or h < 25:
                continue
            
            if y > height * 0.05:
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                solidity = area / hull_area if hull_area > 0 else 0
                
                if solidity > 0.15:
                    cx = x + w // 2
                    cy = y + h // 2
                    hands.append({
                        'bbox': (x, y, w, h),
                        'area': area,
                        'solidity': solidity,
                        'center': (cx, cy),
                        'contour': contour
                    })
    
    hands = sorted(hands, key=lambda h: h['area'], reverse=True)[:2]
    return hands, mask


def apply_jewelry_enhanced(frame, jewelry_img, jewel_config, jewelry_type, cascades, sensitivity, show_debug=False):
    """Enhanced jewelry application with better overlay and detection feedback."""
    if jewelry_img is None:
        return frame, "No Image"
    
    frame_height, frame_width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    faces = cascades['face'].detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=3,
        minSize=(int(frame_width * 0.15), int(frame_height * 0.15))
    )
    
    detection_status = "No Detection"
    
    if jewelry_type == 'necklace':
        if len(faces) > 0:
            x, y, w, h = faces[0]
            detection_status = "Face Detected ✓"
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
                left_eye = eyes[0]
                right_eye = eyes[-1]
                earring_scale = 0.22
                ew = int(face_w * earring_scale * dw)
                eh = int(face_w * earring_scale * 1.3 * dh)
                
                if jewelry_img.shape[2] == 4:
                    resized = cv2.resize(jewelry_img, (ew, eh))
                    ex1, ey1, ew1, eh1 = left_eye
                    ex2, ey2, ew2, eh2 = right_eye
                    eye_level = (ey1 + ey2) // 2
                    lx = face_x + ex1 - int(ew1 * 0.7) + mx
                    ly = face_y + eye_level + int(eh1 * 0.5) + my
                    rx = face_x + ex2 + ew2 - int(ew2 * 0.3) + mx
                    ry = face_y + eye_level + int(eh2 * 0.5) + my
                    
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
            elif len(eyes) == 1:
                detection_status = "Single Eye - Estimating Ears ⚠️"
                eye = eyes[0]
                ex, ey, ew_eye, eh_eye = eye
                earring_scale = 0.22
                ew = int(face_w * earring_scale * dw)
                eh = int(face_w * earring_scale * 1.3 * dh)
                lx = face_x + mx - int(face_w * 0.05)
                ly = face_y + int(face_h * 0.35) + my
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
                detection_status = "Estimating Ears from Face ⚠️"
                earring_scale = 0.22
                ew = int(face_w * earring_scale * dw)
                eh = int(face_w * earring_scale * 1.3 * dh)
                ear_height = int(face_h * 0.35)
                lx = face_x + mx - int(face_w * 0.05)
                ly = face_y + ear_height + my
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
            nw, nh = int(w * 0.13 * dw), int(w * 0.13 * dh)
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
        hands, _ = cascade_hand_detection(frame, face_region, cascades)
        if hands:
            detection_status = f"Cascade: {len(hands)} Hand(s) ✓"
        
        if not hands:
            hands, hand_mask = advanced_hand_detection(frame, face_region, sensitivity)
            detection_status = f"Color: {len(hands)} Hand(s)" if hands else "No Hand Detected"
        
        if show_debug:
            if hand_mask is not None:
                mask_small = cv2.resize(hand_mask, (frame_width // 3, frame_height // 3))
                mask_colored = cv2.applyColorMap(mask_small, cv2.COLORMAP_JET)
                cv2.rectangle(mask_colored, (0, 0), (mask_colored.shape[1]-1, mask_colored.shape[0]-1), 
                             (0, 255, 0), 3)
                frame[10:10+mask_small.shape[0], 10:10+mask_small.shape[1]] = mask_colored
            
            if hands:
                method = f"Cascade ({hands[0]['type']})" if hands[0].get('type') else "Color"
                color = (0, 255, 0) if hands[0].get('type') else (0, 255, 255)
            else:
                method = "No hands"
                color = (0, 0, 255)
            cv2.putText(frame, f"{method}: {len(hands)}", 
                       (20, frame_height - 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        if len(hands) > 0:
            mx, my = jewel_config.get('x', 0), jewel_config.get('y', 0)
            dw, dh = jewel_config.get('dw', 1), jewel_config.get('dh', 1)
            
            for hand in hands:
                hand_x, hand_y, hand_w, hand_h = hand['bbox']
                is_right_hand = hand['center'][0] < frame_width // 2
                finger_offset = 0.52 if is_right_hand else 0.48
                ring_scale = 0.28
                ring_w = int(hand_w * ring_scale * dw)
                ring_h = int(hand_h * ring_scale * 1.0 * dh)
                ring_x = hand_x + int(hand_w * finger_offset) - ring_w // 2 + mx
                ring_y = hand_y + int(hand_h * 0.28) + my
                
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
                
                if show_debug:
                    box_color = (0, 255, 0) if hand.get('type') else (255, 0, 255)
                    cv2.rectangle(frame, (hand_x, hand_y), (hand_x + hand_w, hand_y + hand_h), box_color, 2)
                    cv2.circle(frame, (ring_x + ring_w // 2, ring_y + ring_h // 2), 
                             5, (0, 255, 255), -1)
        else:
            cv2.putText(frame, "Raise hand with fingers UP", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, "Keep away from face", (20, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    
    return frame, detection_status


@app.route('/')
def index():
    """Serve the main HTML page."""
    return send_file('index.html')


@app.route('/api/jewelry')
def get_jewelry():
    """Return all jewelry items."""
    jewellery_config = load_jewellery_data()
    return jsonify(jewellery_config)


@app.route('/api/jewelry/<jewel_id>/image')
def get_jewelry_image(jewel_id):
    """Serve jewelry image."""
    jewellery_config = load_jewellery_data()
    if jewel_id not in jewellery_config:
        return jsonify({'error': 'Jewelry not found'}), 404
    
    jewel_config = jewellery_config[jewel_id]
    img_path = os.path.join(str(BASE_DIR), jewel_config["path"].replace("\\", "/"))
    return send_file(img_path)


@app.route('/api/process-frame', methods=['POST'])
def process_frame():
    """Process a video frame with selected jewelry."""
    try:
        data = request.json
        frame_data = data.get('frame')
        jewelry_id = data.get('jewelry_id')
        sensitivity = data.get('sensitivity', 50)
        show_debug = data.get('show_debug', False)
        mirror = data.get('mirror', True)
        
        # Decode base64 image
        if frame_data.startswith('data:image'):
            frame_data = frame_data.split(',')[1]
        img_data = base64.b64decode(frame_data)
        nparr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'error': 'Failed to decode frame'}), 400
        
        # Mirror if needed
        if mirror:
            frame = cv2.flip(frame, 1)
        
        detection_status = "No Detection"
        
        # Apply jewelry if selected
        if jewelry_id:
            jewellery_config = load_jewellery_data()
            if jewelry_id in jewellery_config:
                jewel_config = jewellery_config[jewelry_id]
                jewelry_img = load_jewelry_image(jewel_config)
                jewelry_type = jewel_config.get('type', 'necklace')
                cascades = load_cascade_classifiers()
                
                frame, detection_status = apply_jewelry_enhanced(
                    frame, jewelry_img, jewel_config, jewelry_type, 
                    cascades, sensitivity, show_debug
                )
        
        # Encode result
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'frame': f'data:image/jpeg;base64,{frame_base64}',
            'detection_status': detection_status
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/capture', methods=['POST'])
def capture_photo():
    """Capture and return photo data."""
    try:
        data = request.json
        frame_data = data.get('frame')
        jewelry_id = data.get('jewelry_id')
        
        if frame_data.startswith('data:image'):
            frame_data = frame_data.split(',')[1]
        img_data = base64.b64decode(frame_data)
        nparr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'error': 'Failed to decode frame'}), 400
        
        # Convert to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Encode as JPEG
        pil_img = Image.fromarray(frame_rgb)
        buf = io.BytesIO()
        pil_img.save(buf, format='JPEG', quality=95)
        buf.seek(0)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        jewelry_name = "NoJewelry"
        if jewelry_id:
            jewellery_config = load_jewellery_data()
            if jewelry_id in jewellery_config:
                jewelry_name = jewellery_config[jewelry_id].get('name', 'Jewelry').replace(' ', '_')
        
        photo_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        
        return jsonify({
            'image': f'data:image/jpeg;base64,{photo_base64}',
            'timestamp': timestamp,
            'jewelry': jewelry_name,
            'filename': f"jewelry_tryon_{jewelry_name}_{timestamp}.jpg"
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Load models on startup
    load_cascade_classifiers()
    load_jewellery_data()
    
    # Get port from environment variable or default to 5001
    port = int(os.environ.get('PORT', 5001))
    # Debug mode only if not in production
    debug = os.environ.get('FLASK_ENV') != 'production'
    
    app.run(host='0.0.0.0', port=port, debug=debug)

