# 💎 Jewelry Try-On - Virtual Jewelry Try-On System

A real-time AR application that lets you virtually try on jewelry using your webcam. Experience how necklaces, earrings, rings, and nose pins look on you before making a purchase!

## 🌟 Features

- **Live Camera Try-On** - See jewelry on yourself in real-time
- **Multiple Jewelry Types** - Necklaces, Earrings, Nose Pins, Rings
- **Photo Capture & Download** - Capture photos while trying on jewelry and download them
- **Advanced Hand Detection** - Improved algorithm for accurate ring placement
- **Adjustable Sensitivity** - Fine-tune detection to your environment
- **Debug Mode** - Visualize what the AI detects
- **Web Interface** - Easy-to-use browser-based UI
- **Real-time Performance** - FPS tracking and quality metrics

---

## 🚀 Quick Start

### 1. Installation

```bash
# Install uv (if not already installed)
# brew install uv

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. Run the App

**Easy way:**
```bash
./start.sh
```

**Manual way:**
```bash
source .venv/bin/activate
streamlit run app.py
```

The app will open in your browser at `http://localhost:8502`

---

## 💍 How to Use

### For Necklaces:
1. Click "📿 Necklaces" filter
2. Select a necklace
3. Start camera
4. Face the camera - necklace appears on your neck!

### For Earrings:
1. Click "👂 Earrings" filter
2. Select earrings
3. Start camera
4. Show both eyes clearly - earrings appear on both ears!

### For Nose Pins:
1. Click "👃 Nose Pins" filter
2. Select a nose pin
3. Start camera
4. Face forward - nose pin appears!

### For Rings:
1. Click "💍 Rings" filter
2. Select a ring
3. Start camera
4. **Important**:
   - ✋ Raise hand with **fingers pointing UP**
   - 🚫 Keep hand **away from your face**
   - 📸 Palm facing camera
   - 🎯 Hold steady in center of frame
5. **If ring doesn't appear**:
   - Adjust "Hand Detection Sensitivity" slider (try 60-70)
   - Enable "Debug Mode" to see what's detected
   - Try better lighting
   - Move hand farther from face

### 📷 Capturing Photos:
1. Try on any jewelry you like
2. Click the **"📷 Capture Photo"** button (top right of the live feed)
3. **Instant Preview** appears ABOVE the camera with your captured photo!
4. **Scroll up** to see the preview (or it appears automatically at the top)
5. Click **"⬇️ Download Photo"** (large purple button) to save immediately
6. Click **"✅ Done"** to hide the preview and continue
7. Click **"📸 Capture Another"** to take another photo
8. View all captured photos in the **Photo Gallery** at the bottom
9. Download any photo or delete unwanted ones with the 🗑️ button

---

## ⚙️ Key Settings

### Sensitivity Slider
- **Lower (10-40)**: More strict, fewer false positives, may miss hands
- **Medium (40-60)**: Balanced (start here)
- **Higher (60-100)**: More sensitive, catches more hands, may detect face

### Debug Mode
- ✅ Enable to see detection mask
- Helps troubleshoot detection issues
- Shows what the AI sees as "hand"

### Quality Settings
- **High**: Best quality, may be slower
- **Medium**: Balanced (recommended)
- **Low**: Faster, lower resolution

---

---

## 💡 Tips for Best Results

### General:
- ✅ **Good lighting** is essential
- ✅ **Plain background** works best
- ✅ Keep **steady** movements
- ✅ Adjust sensitivity if needed

### For Rings:
- ✅ **Fingers UP** (not sideways!)
- ✅ **Away from face** (30cm+)
- ✅ Good hand lighting
- ✅ Try sensitivity 50-70
- ✅ Enable debug mode to see detection
- ✅ Palm facing camera
- ✅ Spread fingers slightly

### If Detection Fails:
1. **Increase sensitivity** slider
2. **Enable debug mode** to see what's detected
3. **Improve lighting** on hand
4. **Move hand away from face**
5. **Try different hand position**
6. **Use plain background**

---

## 📁 Project Structure

```
JewelryTryOn/
├── app.py                   # Main application
├── assets/
│   ├── jewellery/          # Jewelry images (PNG with transparency)
│   ├── configs/
│   │   ├── jewellery.json  # Jewelry configuration
│   │   └── settings.json   # App settings
│   └── model/              # Detection models
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

---

## 🎨 Adding New Jewelry

### Method 1: Auto-Discovery
1. Add PNG image to `assets/jewellery/`
2. Add entry to `assets/configs/jewellery.json`:

```json
{
  "jewel16": {
    "path": "assets/jewellery/my_ring.png",
    "name": "My Custom Ring",
    "type": "ring",
    "x": 0,
    "y": 0,
    "dw": 1,
    "dh": 1
  }
}
```

### Supported Types:
- `"necklace"` - Detected via face, appears on neck
- `"earring"` - Detected via eyes, appears on both ears
- `"nose"` - Detected via face, appears on nose
- `"ring"` - Detected via hand, appears on finger

### Adjustment Parameters:
- `x`, `y`: Position offset in pixels
- `dw`, `dh`: Width/height scale multipliers

---

## 🐛 Troubleshooting

### Camera Not Working
- Allow browser camera permissions
- Close other apps using camera
- Refresh browser page

### Ring Not Detected
- **Increase sensitivity** (try 60-70)
- **Enable debug mode** - see what's detected
- Keep hand **away from face**
- Use **good lighting**
- **Fingers UP**, not sideways
- Try **plain background**

### Face Detected as Hand
- **Decrease sensitivity** (try 30-40)
- This shouldn't happen - face is excluded
- Report as bug if persists

### Slow Performance
- Lower quality setting
- Close other browser tabs
- Reduce camera resolution

### Ring in Wrong Position
- Edit `jewellery.json` x/y values for fine-tuning

---

## 📊 Collection

Current jewelry inventory:
- **5 Necklaces** 📿
- **3 Earrings** 👂
- **4 Nose Pins** 👃
- **3 Rings** 💍

**Total: 15 items**

---

## 🔧 Technical Details

### Hand Detection Algorithm:
1. Convert frame to YCrCb + HSV color spaces
2. Apply skin color masks
3. Exclude face region (prevents false positives)
4. Morphological operations (noise reduction)
5. Find contours
6. Filter by area, aspect ratio, solidity, position
7. Sort by quality score
8. Return top 2 hands

### Detection Improvements:
- ✅ Multi-color space (YCrCb + HSV hybrid)
- ✅ Face exclusion with 60% margin
- ✅ Adaptive thresholds based on sensitivity
- ✅ Morphological filtering
- ✅ Quality scoring system
- ✅ Convexity analysis
- ✅ Position filtering

---

## 📝 Requirements

- Python 3.13+
- Webcam
- Good lighting
- Modern web browser
- Packages: see `requirements.txt`

---

## 🎯 Performance

- **FPS**: 18-25 (depending on version and settings)
- **Detection Accuracy**: ~85% (improved version)
- **Latency**: < 50ms per frame
- **Resolution**: Up to 1280x720

---

## 🆘 Still Having Issues?

If ring detection still not working:

1. **Set sensitivity to 60-70**
2. **Enable debug mode**
3. **Check lighting** - needs to be bright
4. **Plain background** - reduces noise
5. **Hand position**:
   - Fingers UP (not sideways)
   - 30cm from face
   - Center of frame
   - Palm facing camera

---

## 📜 License

This project is for educational/personal use.

---

## 🙏 Credits

Built with:
- OpenCV for computer vision
- Streamlit for web interface
- NumPy for array operations
- Python for everything else

---

**Enjoy trying on jewelry! 💎✨**

For questions or issues, check the debug mode first!

