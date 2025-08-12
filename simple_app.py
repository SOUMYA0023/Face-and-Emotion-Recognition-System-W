import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import sys
from pathlib import Path
import tempfile
import os

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from backend.core.simple_face_recognition import (
    SimpleFaceRecognitionSystem,
    draw_face_boxes,
    load_image
)

# Page configuration
st.set_page_config(
    page_title="Simple Face Recognition",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'face_system' not in st.session_state:
    with st.spinner("Initializing face recognition system..."):
        try:
            st.session_state.face_system = SimpleFaceRecognitionSystem()
            st.session_state.system_ready = True
        except Exception as e:
            st.session_state.system_ready = False
            st.session_state.error_message = str(e)

# Sidebar
st.sidebar.title("🔍 Simple Face Recognition")
st.sidebar.markdown("---")

if st.session_state.get('system_ready', False):
    st.sidebar.success("✅ System Ready")
    known_count = st.session_state.face_system.get_known_faces_count()
    st.sidebar.metric("Known Faces", known_count)
else:
    st.sidebar.error("❌ System Error")
    if 'error_message' in st.session_state:
        st.sidebar.error(st.session_state.error_message)

st.sidebar.markdown("---")

# Navigation
page = st.sidebar.selectbox(
    "Choose Function:",
    ["🏠 Demo", "👤 Add Known Face", "🔍 Recognize Faces", "📊 System Info"]
)

# Helper functions
def pil_to_cv2(pil_image):
    """Convert PIL image to OpenCV format"""
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

def cv2_to_pil(cv2_image):
    """Convert OpenCV image to PIL format"""
    return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))

def display_results(results):
    """Display recognition results in a nice format"""
    if not results:
        st.warning("No faces detected in the image.")
        return
    
    st.subheader(f"📊 Found {len(results)} face(s)")
    
    for i, result in enumerate(results):
        col1, col2, col3, col4 = st.columns([2, 2, 2, 2])
        
        with col1:
            st.write(f"**Face {i+1}:**")
        with col2:
            st.write(f"**Name:** {result['name']}")
        with col3:
            status = "✅ Match" if result['match'] else "❓ Unknown"
            st.write(f"**Status:** {status}")
        with col4:
            if result['distance'] is not None:
                st.write(f"**Distance:** {result['distance']:.3f}")
            else:
                st.write("**Distance:** N/A")

# Main content
if not st.session_state.get('system_ready', False):
    st.error("❌ Face Recognition System Failed to Initialize")
    st.error(f"Error: {st.session_state.get('error_message', 'Unknown error')}")
    st.info("💡 Make sure OpenCV is installed: `pip install opencv-python`")
    st.stop()

if page == "🏠 Demo":
    st.title("🏠 Simple Face Recognition Demo")
    
    st.markdown("""
    Welcome to the Simple Face Recognition System! This demo uses basic computer vision 
    techniques to detect and recognize faces without heavy machine learning dependencies.
    
    **How it works:**
    1. **Face Detection**: Uses OpenCV Haar Cascades to find faces
    2. **Feature Extraction**: Creates simple image-based features 
    3. **Matching**: Compares faces using cosine similarity
    """)
    
    # Quick demo section
    st.subheader("🚀 Quick Test")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Step 1: Add a Known Face**")
        if st.button("➕ Go to Add Known Face", use_container_width=True):
            st.switch_page("simple_app.py")  # This would work in full Streamlit
    
    with col2:
        st.markdown("**Step 2: Test Recognition**")
        if st.button("🔍 Go to Face Recognition", use_container_width=True):
            st.switch_page("simple_app.py")  # This would work in full Streamlit
    
    # System stats
    st.subheader("📊 System Statistics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Known Faces", st.session_state.face_system.get_known_faces_count())
    
    with col2:
        st.metric("Detection Method", "Haar Cascade")
    
    with col3:
        st.metric("Feature Size", "128-dim vector")

elif page == "👤 Add Known Face":
    st.title("👤 Add Known Face")
    
    st.markdown("Upload a clear image of a person's face to add them to the system.")
    
    with st.form("add_face_form"):
        # Person details
        col1, col2 = st.columns(2)
        
        with col1:
            person_name = st.text_input(
                "Person Name *", 
                placeholder="e.g., John Doe",
                help="Enter the full name of the person"
            )
        
        with col2:
            person_id = st.text_input(
                "Person ID *",
                placeholder="e.g., john_doe",
                help="Unique identifier (will be auto-generated if empty)"
            )
        
        # Image upload
        uploaded_file = st.file_uploader(
            "Upload Face Image *",
            type=['jpg', 'jpeg', 'png'],
            help="Choose a clear, front-facing photo"
        )
        
        # Preview image
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.subheader("📷 Image Preview")
            st.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Submit button
        submitted = st.form_submit_button("➕ Add Person", use_container_width=True)
        
        if submitted:
            if not person_name:
                st.error("❌ Person name is required!")
            elif uploaded_file is None:
                st.error("❌ Please upload an image!")
            else:
                # Generate ID if not provided
                if not person_id:
                    person_id = person_name.lower().replace(" ", "_")
                
                with st.spinner("Processing image..."):
                    try:
                        # Convert PIL to OpenCV
                        cv2_image = pil_to_cv2(image)
                        
                        # Add to system
                        success = st.session_state.face_system.add_known_face(
                            person_id, person_name, cv2_image
                        )
                        
                        if success:
                            st.success(f"✅ Successfully added {person_name}!")
                            st.balloons()
                            
                            # Update sidebar
                            st.rerun()
                        else:
                            st.error("❌ No face detected in the image. Please try a different photo.")
                    
                    except Exception as e:
                        st.error(f"❌ Error processing image: {str(e)}")

elif page == "🔍 Recognize Faces":
    st.title("🔍 Face Recognition")
    
    st.markdown("Upload an image to recognize faces using the known faces in the system.")
    
    known_count = st.session_state.face_system.get_known_faces_count()
    
    if known_count == 0:
        st.warning("⚠️ No known faces in the system. Please add some known faces first.")
        if st.button("➕ Add Known Face"):
            # In a real app, this would switch pages
            pass
    else:
        st.info(f"ℹ️ System has {known_count} known face(s) for recognition.")
        
        # Recognition threshold
        threshold = st.slider(
            "Recognition Threshold",
            min_value=0.5,
            max_value=0.95,
            value=0.7,
            step=0.05,
            help="Higher values are more strict (fewer false positives)"
        )
        
        # Image upload
        uploaded_file = st.file_uploader(
            "Upload Image for Recognition",
            type=['jpg', 'jpeg', 'png'],
            help="Upload an image containing faces to recognize"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            
            st.subheader("📤 Uploaded Image")
            st.image(image, caption="Image for Recognition", use_column_width=True)
            
            if st.button("🔍 Recognize Faces", type="primary", use_container_width=True):
                with st.spinner("Recognizing faces..."):
                    try:
                        # Convert PIL to OpenCV
                        cv2_image = pil_to_cv2(image)
                        
                        # Perform recognition
                        results = st.session_state.face_system.recognize_faces(
                            cv2_image, threshold=threshold
                        )
                        
                        # Display results
                        display_results(results)
                        
                        # Show annotated image
                        if results:
                            st.subheader("🖼️ Recognition Results")
                            annotated = draw_face_boxes(cv2_image, results)
                            annotated_pil = cv2_to_pil(annotated)
                            st.image(
                                annotated_pil, 
                                caption="Faces with Recognition Results", 
                                use_column_width=True
                            )
                    
                    except Exception as e:
                        st.error(f"❌ Error during recognition: {str(e)}")

elif page == "📊 System Info":
    st.title("📊 System Information")
    
    # Basic stats
    st.subheader("🔢 Statistics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Known Faces", st.session_state.face_system.get_known_faces_count())
    
    with col2:
        st.metric("Detection Method", "Haar Cascade")
    
    with col3:
        st.metric("Feature Dimensions", "128")
    
    # System details
    st.subheader("⚙️ System Configuration")
    
    config_info = {
        "Face Detection": "OpenCV Haar Cascades",
        "Feature Extraction": "Histogram + LBP-like features",
        "Matching Algorithm": "Cosine Similarity",
        "Dependencies": "OpenCV, NumPy, Streamlit",
        "Model Size": "Lightweight (~50KB)",
        "Processing Speed": "Fast (no GPU required)"
    }
    
    for key, value in config_info.items():
        st.write(f"**{key}:** {value}")
    
    # Known faces list
    st.subheader("👥 Known Faces")
    
    if st.session_state.face_system.known_faces:
        for person_id, person_data in st.session_state.face_system.known_faces.items():
            with st.expander(f"👤 {person_data['name']} ({person_id})"):
                st.write(f"**ID:** {person_id}")
                st.write(f"**Name:** {person_data['name']}")
                st.write(f"**Encodings:** {len(person_data['encodings'])}")
                
                if st.button(f"🗑️ Remove {person_data['name']}", key=f"remove_{person_id}"):
                    if st.session_state.face_system.remove_known_face(person_id):
                        st.success(f"Removed {person_data['name']}")
                        st.rerun()
    else:
        st.info("No known faces in the system.")
    
    # Performance tips
    st.subheader("💡 Performance Tips")
    
    tips = [
        "Use clear, well-lit images for best results",
        "Front-facing photos work better than side profiles",
        "Avoid heavily shadowed or blurry images",
        "The system works better with consistent lighting",
        "Multiple images of the same person improve accuracy"
    ]
    
    for tip in tips:
        st.write(f"• {tip}")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        Simple Face Recognition System | Built with OpenCV & Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
