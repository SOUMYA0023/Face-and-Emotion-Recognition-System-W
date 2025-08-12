# 🔍 Face Recognition System - Quick Start

Welcome to your Face Recognition System! This folder contains a complete, working face recognition solution.

## 🚀 Quick Start (3 Steps)

### 1. Install Dependencies
```bash
pip3 install opencv-python streamlit numpy scipy pillow fastapi uvicorn requests python-dotenv matplotlib
```

### 2. Run the Web Interface
```bash
streamlit run simple_app.py
```

### 3. Open in Browser
Go to: **http://localhost:8501**

## 🎯 What's Included

- ✅ **Face Detection**: OpenCV Haar Cascades
- ✅ **Face Recognition**: Custom feature matching
- ✅ **Web Interface**: Easy-to-use Streamlit app
- ✅ **Command Line Demo**: `python3 simple_demo.py`
- ✅ **Complete Documentation**: See README.md

## 📱 How to Use

1. **Add Known Faces**: Upload photos of people you want to recognize
2. **Test Recognition**: Upload test images to see if faces are recognized
3. **View Results**: See detection boxes and confidence scores

## 🔧 Alternative Commands

```bash
# Command line demo
python3 simple_demo.py

# Easy launcher
python3 run.py

# Full system setup
python3 setup.py
```

## 💡 Tips

- Use clear, front-facing photos for best results
- Good lighting improves accuracy
- The system works without GPU (CPU only)
- JPG and PNG images supported

## 📂 Key Files

- `simple_app.py` - Main web interface
- `simple_demo.py` - Command line demo
- `backend/core/simple_face_recognition.py` - Core engine
- `requirements.txt` - Dependencies list

## 🆘 Troubleshooting

If you get errors:
1. Make sure OpenCV is installed: `pip3 install opencv-python`
2. Check that you're in the "Face Recognition w" folder
3. Run: `python3 -c "import cv2; print('OpenCV OK')"` to test

**Your face recognition system is ready to use!** 🎉

For detailed documentation, see `README.md`.
