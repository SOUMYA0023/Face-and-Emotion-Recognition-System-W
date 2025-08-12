#!/usr/bin/env python3
"""
Simple run script for Face Recognition System
Usage: python run.py [api|frontend|both|demo]
"""

import sys
import subprocess
import time
import threading
from pathlib import Path
import os

def run_api():
    """Run the FastAPI backend"""
    print("🚀 Starting Face Recognition API...")
    try:
        subprocess.run([
            sys.executable, "-m", "backend.api.main"
        ], cwd=Path.cwd())
    except KeyboardInterrupt:
        print("\n⏹️  API server stopped")

def run_frontend():
    """Run the Streamlit frontend"""
    print("🎨 Starting Streamlit frontend...")
    try:
        subprocess.run([
            "streamlit", "run", "frontend/streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0"
        ], cwd=Path.cwd())
    except KeyboardInterrupt:
        print("\n⏹️  Frontend server stopped")

def run_demo():
    """Run the demo script"""
    print("🔍 Running Face Recognition Demo...")
    try:
        subprocess.run([sys.executable, "demo.py"], cwd=Path.cwd())
    except KeyboardInterrupt:
        print("\n⏹️  Demo stopped")

def run_both():
    """Run both API and frontend"""
    print("🚀 Starting Face Recognition System (API + Frontend)...")
    
    # Start API in a separate thread
    api_thread = threading.Thread(target=run_api, daemon=True)
    api_thread.start()
    
    # Wait a moment for API to start
    print("⏳ Waiting for API to start...")
    time.sleep(3)
    
    # Start frontend
    try:
        run_frontend()
    except KeyboardInterrupt:
        print("\n⏹️  System stopped")

def show_usage():
    """Show usage information"""
    usage = """
🔍 Face Recognition System Runner

Usage: python run.py [command]

Commands:
  api        Start only the FastAPI backend (port 8000)
  frontend   Start only the Streamlit frontend (port 8501)  
  both       Start both API and frontend (default)
  demo       Run the interactive demo
  setup      Run the setup script
  
Examples:
  python run.py              # Start both API and frontend
  python run.py api          # Start only the API
  python run.py demo         # Run the demo
  python run.py setup        # Set up the system
  
Access points:
  - Frontend UI: http://localhost:8501
  - API docs: http://localhost:8000/docs
  - API health: http://localhost:8000/health

Make sure you have installed dependencies:
  pip install -r requirements.txt
"""
    print(usage)

def check_dependencies():
    """Check if basic dependencies are available"""
    try:
        import fastapi
        import streamlit
        import cv2
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("💡 Install dependencies with: pip install -r requirements.txt")
        return False

def main():
    """Main function"""
    if len(sys.argv) < 2:
        command = "both"
    else:
        command = sys.argv[1].lower()
    
    # Check dependencies first (except for help and setup)
    if command not in ["help", "setup", "-h", "--help"]:
        if not check_dependencies():
            print("❌ Please install dependencies first:")
            print("   pip install -r requirements.txt")
            print("   or run: python run.py setup")
            return 1
    
    try:
        if command in ["help", "-h", "--help"]:
            show_usage()
        elif command == "api":
            run_api()
        elif command == "frontend":
            run_frontend()
        elif command == "both":
            run_both()
        elif command == "demo":
            run_demo()
        elif command == "setup":
            subprocess.run([sys.executable, "setup.py"])
        else:
            print(f"❌ Unknown command: {command}")
            show_usage()
            return 1
            
        return 0
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Stopped by user")
        return 0
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
