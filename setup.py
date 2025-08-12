#!/usr/bin/env python3
"""
Setup script for Face Recognition System
This script helps set up the development environment and dependencies.
"""

import os
import sys
import subprocess
import urllib.request
import zipfile
from pathlib import Path
import shutil

def print_header(text):
    """Print a formatted header"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60)

def print_step(step_num, text):
    """Print a formatted step"""
    print(f"\n{step_num}. {text}")
    print("-" * 40)

def run_command(command, description="", check=True):
    """Run a shell command with error handling"""
    print(f"Running: {command}")
    try:
        result = subprocess.run(command, shell=True, check=check, 
                              capture_output=True, text=True)
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error {description}: {e}")
        if e.stderr:
            print(f"Error output: {e.stderr}")
        return False

def download_file(url, filename):
    """Download a file with progress indication"""
    try:
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)
        print(f"✅ Downloaded {filename}")
        return True
    except Exception as e:
        print(f"❌ Failed to download {filename}: {e}")
        return False

def setup_directories():
    """Create necessary directories"""
    directories = [
        "uploads/faces",
        "uploads/recognition", 
        "models/pretrained",
        "models/custom",
        "demo_images/known_faces",
        "demo_images/test_images",
        "demo_images/results",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {directory}")

def install_dependencies():
    """Install Python dependencies"""
    print("Installing Python dependencies...")
    
    # Check if virtual environment exists
    if not Path("venv").exists():
        print("Creating virtual environment...")
        if not run_command("python3 -m venv venv", "creating virtual environment"):
            return False
    
    # Activate virtual environment and install dependencies
    if sys.platform == "win32":
        activate_cmd = "venv\\Scripts\\activate"
    else:
        activate_cmd = "source venv/bin/activate"
    
    commands = [
        f"{activate_cmd} && python3 -m pip install --upgrade pip",
        f"{activate_cmd} && python3 -m pip install -r requirements.txt"
    ]
    
    for cmd in commands:
        if not run_command(cmd, "installing dependencies"):
            return False
    
    return True

def download_models():
    """Download required models"""
    models_dir = Path("models/pretrained")
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Download dlib facial landmark predictor
    landmark_model = "shape_predictor_68_face_landmarks.dat"
    if not (models_dir / landmark_model).exists():
        url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
        compressed_file = models_dir / "shape_predictor_68_face_landmarks.dat.bz2"
        
        if download_file(url, str(compressed_file)):
            # Extract the file
            print("Extracting facial landmark model...")
            try:
                import bz2
                with bz2.BZ2File(compressed_file, 'rb') as source:
                    with open(models_dir / landmark_model, 'wb') as target:
                        shutil.copyfileobj(source, target)
                compressed_file.unlink()  # Remove compressed file
                print(f"✅ Extracted {landmark_model}")
            except Exception as e:
                print(f"❌ Failed to extract {landmark_model}: {e}")
                return False
    else:
        print(f"✅ {landmark_model} already exists")
    
    return True

def create_env_file():
    """Create .env file if it doesn't exist"""
    env_file = Path(".env")
    if not env_file.exists():
        print("Creating .env file...")
        
        env_content = """# Database Configuration
DATABASE_URL=sqlite:///face_recognition.db
MONGODB_URL=mongodb://localhost:27017/face_recognition_embeddings

# API Configuration  
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=True

# Face Recognition Settings
SIMILARITY_THRESHOLD=0.6
MAX_FACES_PER_IMAGE=10
IMAGE_RESIZE_WIDTH=640
IMAGE_RESIZE_HEIGHT=480

# Model Configuration
USE_GPU=False
MODEL_PATH=./models/pretrained/
FACENET_MODEL=vggface2.pt

# Security
SECRET_KEY=your-secret-key-change-in-production
ALLOWED_ORIGINS=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:8501"]

# Storage
UPLOAD_DIR=./uploads/
MAX_FILE_SIZE=10485760
"""
        
        with open(env_file, 'w') as f:
            f.write(env_content)
        
        print("✅ Created .env file")
    else:
        print("✅ .env file already exists")

def run_tests():
    """Run basic tests to verify installation"""
    print("Running basic tests...")
    
    test_commands = [
        "python -c 'import cv2; print(f\"OpenCV version: {cv2.__version__}\")'",
        "python -c 'import numpy; print(f\"NumPy version: {numpy.__version__}\")'",
        "python -c 'import PIL; print(f\"Pillow version: {PIL.__version__}\")'",
    ]
    
    for cmd in test_commands:
        if not run_command(cmd, "testing import", check=False):
            print("⚠️  Some imports may have issues, but setup can continue")
    
    # Test if demo can be imported
    if run_command("python -c 'from backend.core.face_recognition import FaceRecognitionSystem; print(\"✅ Core modules can be imported\")'", check=False):
        print("✅ Core face recognition modules are working")
    else:
        print("⚠️  There may be issues with core modules")

def print_completion_message():
    """Print completion message with next steps"""
    print_header("🎉 Setup Complete!")
    
    next_steps = """
Next steps:
1. Activate the virtual environment:
   - Windows: venv\\Scripts\\activate
   - Linux/Mac: source venv/bin/activate

2. Test the installation:
   python demo.py

3. Start the system:
   - Backend API: python -m backend.api.main
   - Frontend: streamlit run frontend/streamlit_app.py

4. Access the application:
   - Frontend: http://localhost:8501
   - API docs: http://localhost:8000/docs

5. For Docker deployment:
   docker-compose up -d

Need help? Check README.md or run python demo.py
"""
    
    print(next_steps)

def main():
    """Main setup function"""
    print_header("🔍 Face Recognition System Setup")
    
    try:
        print_step(1, "Creating directories")
        setup_directories()
        
        print_step(2, "Installing dependencies")
        if not install_dependencies():
            print("❌ Failed to install dependencies. Please check the error messages above.")
            return False
        
        print_step(3, "Downloading required models")
        if not download_models():
            print("❌ Failed to download models. You may need to download them manually.")
            return False
        
        print_step(4, "Creating configuration files")
        create_env_file()
        
        print_step(5, "Running verification tests")
        run_tests()
        
        print_completion_message()
        return True
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Setup interrupted by user")
        return False
    except Exception as e:
        print(f"\n❌ Setup failed with unexpected error: {e}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
