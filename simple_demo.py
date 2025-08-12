#!/usr/bin/env python3
"""
Simple Face Recognition Demo
This demo uses basic computer vision techniques without heavy ML dependencies.
"""

import cv2
import numpy as np
import os
import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from backend.core.simple_face_recognition import (
    SimpleFaceRecognitionSystem,
    draw_face_boxes,
    load_image,
    save_image
)

def main():
    print("🔍 Simple Face Recognition Demo")
    print("=" * 50)
    
    # Initialize the face recognition system
    print("\n1. Initializing face recognition system...")
    try:
        face_system = SimpleFaceRecognitionSystem()
        print("✅ Face recognition system initialized!")
    except Exception as e:
        print(f"❌ Failed to initialize: {e}")
        return
    
    # Create demo directories
    demo_dir = Path("demo_images")
    demo_dir.mkdir(exist_ok=True)
    known_faces_dir = demo_dir / "known_faces"
    test_images_dir = demo_dir / "test_images"
    results_dir = demo_dir / "results"
    
    for directory in [known_faces_dir, test_images_dir, results_dir]:
        directory.mkdir(exist_ok=True)
    
    print(f"\n2. Demo directories ready:")
    print(f"   📁 Known faces: {known_faces_dir}")
    print(f"   📁 Test images: {test_images_dir}")
    print(f"   📁 Results: {results_dir}")
    
    # Check for known face images
    known_images = list(known_faces_dir.glob("*.jpg")) + list(known_faces_dir.glob("*.png"))
    
    if not known_images:
        print(f"\n⚠️  No known face images found!")
        print(f"   Please add face images to: {known_faces_dir}")
        print(f"   Name format: person_name.jpg (e.g., john_doe.jpg)")
        
        # Try webcam demo if no images
        if input("\n   Try webcam demo instead? (y/n): ").lower() == 'y':
            webcam_demo(face_system, results_dir)
        return
    
    # Load known faces
    print(f"\n3. Loading {len(known_images)} known face(s)...")
    for image_path in known_images:
        person_name = image_path.stem.replace("_", " ").title()
        person_id = image_path.stem.lower()
        
        print(f"   📸 Loading: {person_name}")
        image = load_image(str(image_path))
        
        if image is not None:
            success = face_system.add_known_face(person_id, person_name, image)
            if success:
                print(f"   ✅ Added: {person_name}")
            else:
                print(f"   ❌ Failed: {person_name} (no face detected)")
        else:
            print(f"   ❌ Could not load: {image_path}")
    
    total_known = face_system.get_known_faces_count()
    print(f"\n   📊 Successfully loaded {total_known} known face(s)")
    
    if total_known == 0:
        print("❌ No faces were loaded. Please check your images.")
        return
    
    # Test recognition
    test_images = list(test_images_dir.glob("*.jpg")) + list(test_images_dir.glob("*.png"))
    
    if not test_images:
        print(f"\n⚠️  No test images found in {test_images_dir}")
        
        # Offer webcam demo
        if input("\n   Try webcam demo? (y/n): ").lower() == 'y':
            webcam_demo(face_system, results_dir)
        else:
            print("   Add test images to see face recognition in action!")
        return
    
    print(f"\n4. Testing recognition on {len(test_images)} image(s)...")
    
    for test_path in test_images:
        print(f"\n   🔍 Processing: {test_path.name}")
        
        image = load_image(str(test_path))
        if image is None:
            print(f"   ❌ Could not load: {test_path}")
            continue
        
        # Recognize faces
        results = face_system.recognize_faces(image, threshold=0.7)
        print(f"   📊 Found {len(results)} face(s)")
        
        # Show results
        for i, result in enumerate(results):
            status = "✅ RECOGNIZED" if result['match'] else "❓ UNKNOWN"
            distance = f"(distance: {result['distance']:.3f})" if result['distance'] else ""
            print(f"      Face {i+1}: {result['name']} {status} {distance}")
        
        # Save annotated result
        if results:
            annotated = draw_face_boxes(image, results)
            result_path = results_dir / f"result_{test_path.name}"
            
            if save_image(annotated, str(result_path)):
                print(f"   💾 Saved result: {result_path}")
        else:
            print("   ℹ️  No faces detected")
    
    print(f"\n🎉 Demo complete! Check results in: {results_dir}")

def webcam_demo(face_system, results_dir):
    """Live webcam demonstration"""
    print("\n📹 Starting webcam demo...")
    print("   Controls: 'q' to quit, 's' to save frame, 'space' to pause")
    
    # Try to open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not access webcam")
        return
    
    paused = False
    frame_count = 0
    
    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Failed to read from webcam")
                    break
                
                # Perform recognition every 5 frames for better performance
                if frame_count % 5 == 0:
                    results = face_system.recognize_faces(frame, threshold=0.7)
                    display_frame = draw_face_boxes(frame, results)
                    
                    # Show recognition info
                    info_text = f"Faces: {len(results)}, Known: {face_system.get_known_faces_count()}"
                    cv2.putText(display_frame, info_text, (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                else:
                    display_frame = frame
            
            # Display frame
            cv2.imshow('Simple Face Recognition Demo', display_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                save_path = results_dir / f"webcam_capture_{frame_count}.jpg"
                if save_image(display_frame, str(save_path)):
                    print(f"   💾 Saved: {save_path}")
            elif key == ord(' '):
                paused = not paused
                print(f"   {'⏸️  Paused' if paused else '▶️  Resumed'}")
            
            frame_count += 1
    
    except KeyboardInterrupt:
        print("\n   ⏹️  Stopped by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("   📹 Webcam demo ended")

def create_sample_images():
    """Provide instructions for sample images"""
    print("\n📝 Sample Images Guide:")
    print("=" * 30)
    print("To test this demo, you need:")
    print("\n1. Known face images in demo_images/known_faces/:")
    print("   - person1.jpg, person2.jpg, etc.")
    print("   - Clear, front-facing photos work best")
    print("   - One person per image")
    
    print("\n2. Test images in demo_images/test_images/:")
    print("   - Any images containing faces")
    print("   - Can contain multiple people")
    print("   - System will try to recognize faces")
    
    print("\n💡 Tips:")
    print("   - Use good lighting and clear images")
    print("   - Avoid heavy shadows or blurry photos")
    print("   - JPG and PNG formats supported")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Demo stopped by user")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        print("\n💡 Make sure OpenCV is installed: pip install opencv-python")
    
    print("\n👋 Thanks for trying the Simple Face Recognition Demo!")
    
    # Show sample images guide if needed
    if input("\nShow sample images guide? (y/n): ").lower() == 'y':
        create_sample_images()
