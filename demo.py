#!/usr/bin/env python3
"""
Demo script for Face Recognition System
This script demonstrates basic functionality of the face recognition system.
"""

import os
import sys
import cv2
import numpy as np
import logging
from pathlib import Path

# Add the project root to Python path
sys.path.append(str(Path(__file__).parent))

from backend.core.face_recognition import (
    FaceRecognitionSystem, 
    draw_face_boxes, 
    load_image, 
    save_image
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def demo_basic_functionality():
    """Demonstrate basic face recognition functionality"""
    print("🔍 Face Recognition System Demo")
    print("=" * 50)
    
    # Initialize the face recognition system
    print("\n1. Initializing face recognition system...")
    try:
        # Use simpler methods for demo to avoid model dependencies
        face_system = FaceRecognitionSystem(
            detection_method="haar",  # Use Haar instead of MTCNN for simplicity
            encoding_method="face_recognition"  # Use face_recognition library
        )
        print("✅ Face recognition system initialized successfully!")
    except Exception as e:
        print(f"❌ Failed to initialize face recognition system: {e}")
        print("💡 Make sure you have installed all dependencies with: pip install -r requirements.txt")
        return
    
    # Create demo directory structure
    demo_dir = Path("demo_images")
    demo_dir.mkdir(exist_ok=True)
    known_faces_dir = demo_dir / "known_faces"
    test_images_dir = demo_dir / "test_images"
    results_dir = demo_dir / "results"
    
    known_faces_dir.mkdir(exist_ok=True)
    test_images_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    
    print(f"\n2. Demo directories created:")
    print(f"   📁 Known faces: {known_faces_dir}")
    print(f"   📁 Test images: {test_images_dir}")
    print(f"   📁 Results: {results_dir}")
    
    # Check for existing images
    known_face_images = list(known_faces_dir.glob("*.jpg")) + list(known_faces_dir.glob("*.png"))
    test_images = list(test_images_dir.glob("*.jpg")) + list(test_images_dir.glob("*.png"))
    
    if not known_face_images:
        print(f"\n⚠️  No known face images found in {known_faces_dir}")
        print("   Please add some face images to this directory with format: PersonName.jpg")
        print("   Example: john_doe.jpg, jane_smith.png")
        return
    
    # Load known faces
    print(f"\n3. Loading known faces...")
    for image_path in known_face_images:
        person_name = image_path.stem.replace("_", " ").title()
        person_id = image_path.stem.lower()
        
        print(f"   📸 Loading face for: {person_name}")
        
        image = load_image(str(image_path))
        if image is not None:
            success = face_system.add_known_face(person_id, person_name, image)
            if success:
                print(f"   ✅ Successfully added {person_name}")
            else:
                print(f"   ❌ Failed to add {person_name} (no face detected or encoding failed)")
        else:
            print(f"   ❌ Failed to load image: {image_path}")
    
    print(f"\n   📊 Total known faces loaded: {face_system.get_known_faces_count()}")
    
    if face_system.get_known_faces_count() == 0:
        print("❌ No faces were successfully loaded. Please check your images.")
        return
    
    # Test face recognition
    if not test_images:
        print(f"\n⚠️  No test images found in {test_images_dir}")
        print("   Please add some test images to recognize faces in them.")
        
        # Try to use webcam for demo
        print("\n4. Attempting to use webcam for live demo...")
        try:
            webcam_demo(face_system, results_dir)
        except Exception as e:
            print(f"❌ Webcam demo failed: {e}")
        return
    
    print(f"\n4. Testing face recognition on {len(test_images)} image(s)...")
    
    for test_image_path in test_images:
        print(f"\n   🔍 Processing: {test_image_path.name}")
        
        image = load_image(str(test_image_path))
        if image is None:
            print(f"   ❌ Failed to load test image: {test_image_path}")
            continue
        
        # Perform face recognition
        results = face_system.recognize_faces(image, threshold=0.6)
        
        print(f"   📊 Results: {len(results)} face(s) detected")
        
        for i, result in enumerate(results):
            status = "✅ MATCH" if result['match'] else "❌ NO MATCH"
            distance = f"(distance: {result['distance']:.4f})" if result['distance'] else ""
            print(f"      Face {i+1}: {result['name']} {status} {distance}")
        
        # Draw bounding boxes and save result
        if results:
            result_image = draw_face_boxes(image, results)
            result_path = results_dir / f"result_{test_image_path.name}"
            
            if save_image(result_image, str(result_path)):
                print(f"   💾 Result saved: {result_path}")
            else:
                print(f"   ❌ Failed to save result")
        else:
            print("   ℹ️  No faces detected in image")
    
    print(f"\n🎉 Demo completed! Check the results in: {results_dir}")

def webcam_demo(face_system, results_dir):
    """Live webcam demo"""
    print("   📹 Starting webcam demo (press 'q' to quit, 's' to save frame)...")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise Exception("Could not open webcam")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("   ❌ Failed to read from webcam")
            break
        
        # Perform face recognition every 5 frames for better performance
        if frame_count % 5 == 0:
            results = face_system.recognize_faces(frame, threshold=0.6)
            frame_with_boxes = draw_face_boxes(frame, results)
        
        # Display frame
        cv2.imshow('Face Recognition Demo - Press q to quit, s to save', frame_with_boxes)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save current frame
            save_path = results_dir / f"webcam_capture_{frame_count}.jpg"
            if save_image(frame_with_boxes, str(save_path)):
                print(f"   💾 Frame saved: {save_path}")
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    print("   📹 Webcam demo ended")

def create_sample_instructions():
    """Create sample instructions for users"""
    instructions = """
🔍 Face Recognition System Demo Instructions
===========================================

To run this demo successfully:

1. Install dependencies:
   pip install -r requirements.txt

2. Create sample images:
   - Add face images to: demo_images/known_faces/
   - Name format: person_name.jpg (e.g., john_doe.jpg, jane_smith.png)
   - Use clear, front-facing photos

3. Add test images:
   - Add images to test recognition: demo_images/test_images/
   - These can contain multiple faces or the same people from known_faces

4. Run the demo:
   python demo.py

5. Check results:
   - Results will be saved in: demo_images/results/
   - Look for images with bounding boxes around detected faces

Tips for best results:
- Use clear, well-lit face images
- Ensure faces are clearly visible and front-facing
- Avoid heavily shadowed or blurry images
- Images should contain primarily the person's face

If you encounter issues:
- Check that your images are valid (jpg, png)
- Ensure faces are clearly visible in the images
- Try adjusting the recognition threshold (0.4-0.8 range)
"""
    
    with open("DEMO_INSTRUCTIONS.md", "w") as f:
        f.write(instructions)
    
    print("📝 Demo instructions saved to DEMO_INSTRUCTIONS.md")

def main():
    """Main demo function"""
    try:
        # Create instructions file
        create_sample_instructions()
        
        # Run the demo
        demo_basic_functionality()
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        logger.exception("Demo failed")
    
    print("\n👋 Thanks for trying the Face Recognition System!")

if __name__ == "__main__":
    main()
