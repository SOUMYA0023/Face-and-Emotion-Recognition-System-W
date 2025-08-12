import streamlit as st
import requests
import cv2
import numpy as np
from PIL import Image
import io
import base64
import json
import pandas as pd
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Any
import time
import os

# Page configuration
st.set_page_config(
    page_title="Face Recognition System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
API_BASE_URL = "http://localhost:8000"

# Helper functions
def make_api_request(method: str, endpoint: str, **kwargs) -> Dict[str, Any]:
    """Make API request to the backend"""
    url = f"{API_BASE_URL}{endpoint}"
    try:
        if method.upper() == "GET":
            response = requests.get(url, **kwargs)
        elif method.upper() == "POST":
            response = requests.post(url, **kwargs)
        elif method.upper() == "PUT":
            response = requests.put(url, **kwargs)
        elif method.upper() == "DELETE":
            response = requests.delete(url, **kwargs)
        else:
            st.error(f"Unsupported method: {method}")
            return {}
        
        response.raise_for_status()
        return response.json()
    
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return {}

def load_image_from_file(uploaded_file) -> np.ndarray:
    """Load image from uploaded file"""
    try:
        image = Image.open(uploaded_file)
        return np.array(image)
    except Exception as e:
        st.error(f"Error loading image: {str(e)}")
        return None

def display_image_with_boxes(image: np.ndarray, results: List[Dict], title: str = "Recognition Results"):
    """Display image with bounding boxes"""
    if not results:
        st.image(image, caption=title, use_column_width=True)
        return
    
    # Draw bounding boxes
    image_with_boxes = image.copy()
    for result in results:
        bbox = result['bbox']
        x, y, w, h = bbox
        
        # Choose color based on match
        color = (0, 255, 0) if result['match'] else (0, 0, 255)  # Green for match, red for no match
        
        # Draw rectangle
        cv2.rectangle(image_with_boxes, (x, y), (x + w, y + h), color, 2)
        
        # Draw label
        label = f"{result['name']}"
        if result['distance']:
            label += f" ({result['distance']:.2f})"
        
        cv2.putText(image_with_boxes, label, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    st.image(image_with_boxes, caption=title, use_column_width=True)

# Sidebar
st.sidebar.title("🔍 Face Recognition System")
st.sidebar.markdown("---")

# Navigation
page = st.sidebar.selectbox(
    "Navigate to:",
    ["Dashboard", "Person Management", "Face Recognition", "System Logs", "System Stats"]
)

st.sidebar.markdown("---")

# System health check
try:
    health_response = make_api_request("GET", "/health")
    if health_response:
        st.sidebar.success("✅ System Online")
        st.sidebar.metric("Known Faces", health_response.get('known_faces', 0))
    else:
        st.sidebar.error("❌ System Offline")
except:
    st.sidebar.error("❌ Cannot connect to backend")

st.sidebar.markdown("---")
st.sidebar.info("💡 Make sure the backend API is running on port 8000")

# Main content
if page == "Dashboard":
    st.title("🏠 Dashboard")
    st.markdown("Welcome to the Face Recognition System Dashboard")
    
    # Get system stats
    stats_response = make_api_request("GET", "/system/stats")
    
    if stats_response:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Persons", stats_response.get('total_persons', 0))
        
        with col2:
            st.metric("Known Faces", stats_response.get('known_faces', 0))
        
        with col3:
            st.metric("Recent Recognitions", stats_response.get('recent_recognitions', 0))
        
        with col4:
            st.metric("Success Rate", f"{stats_response.get('success_rate', 0)}%")
        
        st.markdown("---")
        
        # System info
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("System Configuration")
            st.info(f"**Detection Method:** {stats_response.get('detection_method', 'N/A')}")
            st.info(f"**Encoding Method:** {stats_response.get('encoding_method', 'N/A')}")
        
        with col2:
            st.subheader("System Status")
            st.success(f"**System Uptime:** {stats_response.get('system_uptime', 'N/A')}")
    
    # Recent activity
    st.markdown("---")
    st.subheader("📊 Recent Activity")
    
    logs_response = make_api_request("GET", "/recognize/logs", params={"limit": 10})
    
    if logs_response and logs_response.get('logs'):
        logs_df = pd.DataFrame(logs_response['logs'])
        logs_df['recognition_time'] = pd.to_datetime(logs_df['recognition_time'])
        
        # Display recent logs
        for _, log in logs_df.iterrows():
            status_icon = "✅" if log['is_match'] else "❌"
            person_info = f"Person ID: {log['person_id']}" if log['person_id'] else "Unknown Person"
            
            with st.expander(f"{status_icon} {log['recognition_time'].strftime('%Y-%m-%d %H:%M:%S')} - {person_info}"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.write(f"**Confidence:** {log['confidence_score']:.2f}")
                with col2:
                    st.write(f"**Distance:** {log['distance']:.4f}" if log['distance'] else "**Distance:** N/A")
                with col3:
                    st.write(f"**Source:** {log['source']}")
    else:
        st.info("No recent activity found")

elif page == "Person Management":
    st.title("👥 Person Management")
    
    # Tabs for different operations
    tab1, tab2, tab3 = st.tabs(["➕ Add Person", "📋 View Persons", "🔍 Person Details"])
    
    with tab1:
        st.subheader("Add New Person")
        
        with st.form("add_person_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                person_id = st.text_input("Person ID*", help="Unique identifier for the person")
                name = st.text_input("Full Name*")
                email = st.text_input("Email")
            
            with col2:
                phone = st.text_input("Phone")
                department = st.text_input("Department")
                position = st.text_input("Position")
            
            notes = st.text_area("Notes")
            
            submitted = st.form_submit_button("Add Person")
            
            if submitted:
                if not person_id or not name:
                    st.error("Person ID and Name are required!")
                else:
                    person_data = {
                        "id": person_id,
                        "name": name,
                        "email": email if email else None,
                        "phone": phone if phone else None,
                        "department": department if department else None,
                        "position": position if position else None,
                        "notes": notes if notes else None
                    }
                    
                    response = make_api_request("POST", "/persons", json=person_data)
                    
                    if response:
                        st.success(f"✅ Person '{name}' added successfully!")
                        st.rerun()
    
    with tab2:
        st.subheader("All Persons")
        
        # Get all persons
        persons_response = make_api_request("GET", "/persons")
        
        if persons_response:
            if persons_response:
                df = pd.DataFrame(persons_response)
                df['created_at'] = pd.to_datetime(df['created_at']).dt.strftime('%Y-%m-%d %H:%M')
                
                # Display as table
                st.dataframe(
                    df[['id', 'name', 'email', 'department', 'position', 'created_at']],
                    use_container_width=True
                )
                
                # Delete person section
                st.markdown("---")
                st.subheader("🗑️ Delete Person")
                person_to_delete = st.selectbox(
                    "Select person to delete:",
                    options=[p['id'] for p in persons_response],
                    format_func=lambda x: f"{x} - {next(p['name'] for p in persons_response if p['id'] == x)}"
                )
                
                if st.button("Delete Person", type="secondary"):
                    if st.session_state.get('confirm_delete'):
                        response = make_api_request("DELETE", f"/persons/{person_to_delete}")
                        if response:
                            st.success("Person deleted successfully!")
                            st.rerun()
                    else:
                        st.session_state.confirm_delete = True
                        st.warning("Click again to confirm deletion")
            else:
                st.info("No persons found")
    
    with tab3:
        st.subheader("Person Details & Face Management")
        
        # Get all persons for selection
        persons_response = make_api_request("GET", "/persons")
        
        if persons_response:
            person_ids = [p['id'] for p in persons_response]
            selected_person_id = st.selectbox(
                "Select Person:",
                options=person_ids,
                format_func=lambda x: f"{x} - {next(p['name'] for p in persons_response if p['id'] == x)}"
            )
            
            if selected_person_id:
                # Get person details
                person_response = make_api_request("GET", f"/persons/{selected_person_id}")
                
                if person_response:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("👤 Person Information")
                        st.write(f"**ID:** {person_response['id']}")
                        st.write(f"**Name:** {person_response['name']}")
                        st.write(f"**Email:** {person_response.get('email', 'N/A')}")
                        st.write(f"**Phone:** {person_response.get('phone', 'N/A')}")
                        st.write(f"**Department:** {person_response.get('department', 'N/A')}")
                        st.write(f"**Position:** {person_response.get('position', 'N/A')}")
                    
                    with col2:
                        st.subheader("📷 Add Face Image")
                        uploaded_file = st.file_uploader(
                            "Upload face image",
                            type=['jpg', 'jpeg', 'png'],
                            help="Upload a clear image of the person's face"
                        )
                        
                        is_primary = st.checkbox("Set as primary image")
                        
                        if uploaded_file and st.button("Upload Face"):
                            files = {"file": uploaded_file.getvalue()}
                            data = {"is_primary": is_primary}
                            
                            response = make_api_request(
                                "POST", 
                                f"/persons/{selected_person_id}/faces",
                                files={"file": uploaded_file},
                                data=data
                            )
                            
                            if response:
                                st.success("Face image uploaded successfully!")
                                st.rerun()
                    
                    # Display existing faces
                    st.markdown("---")
                    st.subheader("🖼️ Existing Face Images")
                    
                    faces_response = make_api_request("GET", f"/persons/{selected_person_id}/faces")
                    
                    if faces_response and faces_response.get('faces'):
                        faces = faces_response['faces']
                        
                        cols = st.columns(min(len(faces), 3))
                        
                        for i, face in enumerate(faces):
                            with cols[i % 3]:
                                # Note: In a real deployment, you'd need to serve the images properly
                                st.write(f"**Image ID:** {face['id']}")
                                st.write(f"**Primary:** {'Yes' if face['is_primary'] else 'No'}")
                                st.write(f"**Created:** {face['created_at'][:10]}")
                    else:
                        st.info("No face images found for this person")

elif page == "Face Recognition":
    st.title("🔍 Face Recognition")
    
    st.markdown("Upload an image to recognize faces")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png'],
        help="Upload an image containing faces to recognize"
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        threshold = st.slider(
            "Recognition Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.6,
            step=0.1,
            help="Lower values are more strict, higher values are more lenient"
        )
    
    with col2:
        save_result = st.checkbox("Save annotated result", value=True)
    
    if uploaded_file:
        # Display uploaded image
        st.subheader("📤 Uploaded Image")
        image = load_image_from_file(uploaded_file)
        if image is not None:
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Recognize faces button
            if st.button("🔍 Recognize Faces", type="primary"):
                with st.spinner("Processing..."):
                    # Prepare files for API request
                    uploaded_file.seek(0)  # Reset file pointer
                    files = {"file": uploaded_file}
                    data = {
                        "threshold": threshold,
                        "save_result": save_result
                    }
                    
                    response = make_api_request(
                        "POST",
                        "/recognize",
                        files=files,
                        data=data
                    )
                    
                    if response:
                        st.success(f"✅ Recognition completed! Found {response['faces_detected']} face(s)")
                        st.info(f"⏱️ Processing time: {response['processing_time']:.2f} seconds")
                        
                        # Display results
                        if response['results']:
                            st.subheader("📊 Recognition Results")
                            
                            # Create results dataframe
                            results_data = []
                            for result in response['results']:
                                results_data.append({
                                    'Name': result['name'],
                                    'Match': '✅ Yes' if result['match'] else '❌ No',
                                    'Confidence': f"{result['confidence']:.2f}",
                                    'Distance': f"{result['distance']:.4f}" if result['distance'] else "N/A",
                                    'BBox': f"({result['bbox'][0]}, {result['bbox'][1]}, {result['bbox'][2]}, {result['bbox'][3]})"
                                })
                            
                            results_df = pd.DataFrame(results_data)
                            st.dataframe(results_df, use_container_width=True)
                            
                            # Display annotated image if available
                            if response.get('image_url') and save_result:
                                st.subheader("🖼️ Annotated Result")
                                result_image_url = f"{API_BASE_URL}{response['image_url']}"
                                st.image(result_image_url, caption="Recognition Results", use_column_width=True)
                        else:
                            st.warning("No faces detected in the image")

elif page == "System Logs":
    st.title("📋 System Logs")
    
    col1, col2 = st.columns(2)
    
    with col1:
        limit = st.selectbox("Number of logs", [10, 50, 100, 200], index=2)
    
    with col2:
        # Get all persons for filtering
        persons_response = make_api_request("GET", "/persons")
        person_filter = None
        
        if persons_response:
            person_options = ["All"] + [f"{p['id']} - {p['name']}" for p in persons_response]
            selected_person = st.selectbox("Filter by person", person_options)
            
            if selected_person != "All":
                person_filter = selected_person.split(" - ")[0]
    
    # Get logs
    params = {"limit": limit}
    if person_filter:
        params["person_id"] = person_filter
    
    logs_response = make_api_request("GET", "/recognize/logs", params=params)
    
    if logs_response and logs_response.get('logs'):
        st.subheader(f"📊 Recognition Logs (Last {len(logs_response['logs'])} entries)")
        
        logs_df = pd.DataFrame(logs_response['logs'])
        logs_df['recognition_time'] = pd.to_datetime(logs_df['recognition_time'])
        
        # Display logs table
        display_df = logs_df.copy()
        display_df['Status'] = display_df['is_match'].apply(lambda x: '✅ Match' if x else '❌ No Match')
        display_df['Time'] = display_df['recognition_time'].dt.strftime('%Y-%m-%d %H:%M:%S')
        display_df['Confidence'] = display_df['confidence_score'].round(3)
        display_df['Distance'] = display_df['distance'].round(4)
        
        st.dataframe(
            display_df[['Time', 'person_id', 'Status', 'Confidence', 'Distance', 'source']],
            use_container_width=True
        )
        
        # Charts
        st.markdown("---")
        st.subheader("📈 Analytics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Success rate over time
            hourly_stats = logs_df.groupby(logs_df['recognition_time'].dt.floor('H')).agg({
                'is_match': ['count', 'sum']
            }).reset_index()
            
            hourly_stats.columns = ['Hour', 'Total', 'Matches']
            hourly_stats['Success_Rate'] = (hourly_stats['Matches'] / hourly_stats['Total'] * 100).round(2)
            
            fig_success = px.line(
                hourly_stats, 
                x='Hour', 
                y='Success_Rate',
                title='Recognition Success Rate Over Time',
                labels={'Success_Rate': 'Success Rate (%)'}
            )
            st.plotly_chart(fig_success, use_container_width=True)
        
        with col2:
            # Recognition distribution
            match_counts = logs_df['is_match'].value_counts()
            
            fig_pie = px.pie(
                values=match_counts.values,
                names=['Match' if x else 'No Match' for x in match_counts.index],
                title='Recognition Results Distribution'
            )
            st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("No logs found")

elif page == "System Stats":
    st.title("📊 System Statistics")
    
    # Get system stats
    stats_response = make_api_request("GET", "/system/stats")
    
    if stats_response:
        # Main metrics
        st.subheader("📈 Key Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Total Persons",
                stats_response.get('total_persons', 0),
                help="Number of registered persons"
            )
        
        with col2:
            st.metric(
                "Known Faces",
                stats_response.get('known_faces', 0),
                help="Total face encodings in the system"
            )
        
        with col3:
            st.metric(
                "Recent Recognitions",
                stats_response.get('recent_recognitions', 0),
                help="Recognition attempts in recent period"
            )
        
        with col4:
            st.metric(
                "Success Rate",
                f"{stats_response.get('success_rate', 0)}%",
                help="Percentage of successful recognitions"
            )
        
        st.markdown("---")
        
        # System configuration
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("⚙️ System Configuration")
            st.info(f"**Detection Method:** {stats_response.get('detection_method', 'N/A')}")
            st.info(f"**Encoding Method:** {stats_response.get('encoding_method', 'N/A')}")
            
        with col2:
            st.subheader("🖥️ System Status")
            st.success("**Status:** Online ✅")
            st.info(f"**Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Performance metrics
        st.markdown("---")
        st.subheader("🚀 Performance Analysis")
        
        # Get detailed logs for analysis
        logs_response = make_api_request("GET", "/recognize/logs", params={"limit": 1000})
        
        if logs_response and logs_response.get('logs'):
            logs_df = pd.DataFrame(logs_response['logs'])
            logs_df['recognition_time'] = pd.to_datetime(logs_df['recognition_time'])
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Daily activity
                daily_activity = logs_df.groupby(
                    logs_df['recognition_time'].dt.date
                ).size().reset_index()
                daily_activity.columns = ['Date', 'Recognitions']
                
                fig_daily = px.bar(
                    daily_activity.tail(30),  # Last 30 days
                    x='Date',
                    y='Recognitions',
                    title='Daily Recognition Activity (Last 30 Days)'
                )
                st.plotly_chart(fig_daily, use_container_width=True)
            
            with col2:
                # Confidence score distribution
                fig_conf = px.histogram(
                    logs_df,
                    x='confidence_score',
                    nbins=20,
                    title='Confidence Score Distribution'
                )
                st.plotly_chart(fig_conf, use_container_width=True)
    
    else:
        st.error("Unable to load system statistics")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        Face Recognition System v1.0 | Built with Streamlit & FastAPI
    </div>
    """,
    unsafe_allow_html=True
)
