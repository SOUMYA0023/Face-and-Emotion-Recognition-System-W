from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Form, status
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import cv2
import numpy as np
import os
import uuid
import shutil
from datetime import datetime
import json
import logging
from io import BytesIO
from PIL import Image
import base64

# Import our custom modules
from backend.core.face_recognition import FaceRecognitionSystem, draw_face_boxes, load_image
from backend.core.database import db_manager, embedding_manager, Person, RecognitionLog
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Face Recognition System API",
    description="A comprehensive face recognition system with detection, encoding, and matching capabilities",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=json.loads(os.getenv("ALLOWED_ORIGINS", '["*"]')),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create upload directory
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(f"{UPLOAD_DIR}/faces", exist_ok=True)
os.makedirs(f"{UPLOAD_DIR}/recognition", exist_ok=True)

# Mount static files
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")

# Initialize face recognition system
face_system = FaceRecognitionSystem()

# Pydantic models
class PersonCreate(BaseModel):
    id: str
    name: str
    email: Optional[str] = None
    phone: Optional[str] = None
    department: Optional[str] = None
    position: Optional[str] = None
    notes: Optional[str] = None

class PersonUpdate(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    department: Optional[str] = None
    position: Optional[str] = None
    notes: Optional[str] = None

class PersonResponse(BaseModel):
    id: str
    name: str
    email: Optional[str]
    phone: Optional[str]
    department: Optional[str]
    position: Optional[str]
    notes: Optional[str]
    created_at: datetime
    updated_at: datetime
    is_active: bool

class RecognitionResult(BaseModel):
    bbox: List[int]
    confidence: float
    person_id: Optional[str]
    name: str
    distance: Optional[float]
    match: bool

class RecognitionResponse(BaseModel):
    results: List[RecognitionResult]
    image_url: Optional[str]
    processing_time: float
    faces_detected: int

# Utility functions
def save_uploaded_file(file: UploadFile, directory: str) -> str:
    """Save uploaded file and return path"""
    file_extension = file.filename.split('.')[-1] if '.' in file.filename else 'jpg'
    filename = f"{uuid.uuid4()}.{file_extension}"
    file_path = os.path.join(directory, filename)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    return file_path

def load_known_faces_from_db():
    """Load known faces from database into the face recognition system"""
    try:
        persons = db_manager.get_all_persons()
        for person in persons:
            embeddings = embedding_manager.get_embeddings_by_person(person.id)
            if embeddings:
                face_system.known_faces[person.id] = {
                    'name': person.name,
                    'encodings': [emb['embedding'] for emb in embeddings]
                }
        logger.info(f"Loaded {len(persons)} known faces from database")
    except Exception as e:
        logger.error(f"Error loading known faces: {str(e)}")

# Load known faces on startup
@app.on_event("startup")
async def startup_event():
    load_known_faces_from_db()

# API Routes

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Face Recognition System API",
        "version": "1.0.0",
        "endpoints": {
            "persons": "/persons",
            "recognition": "/recognize",
            "live_recognition": "/recognize/live",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow(),
        "known_faces": face_system.get_known_faces_count(),
        "database": "connected"
    }

# Person management endpoints
@app.post("/persons", response_model=PersonResponse)
async def create_person(person: PersonCreate):
    """Create a new person"""
    try:
        # Check if person already exists
        existing_person = db_manager.get_person(person.id)
        if existing_person:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Person with this ID already exists"
            )
        
        person_data = person.dict()
        created_person = db_manager.create_person(person_data)
        return PersonResponse(**created_person.__dict__)
    
    except Exception as e:
        logger.error(f"Error creating person: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.get("/persons", response_model=List[PersonResponse])
async def get_all_persons(active_only: bool = True):
    """Get all persons"""
    try:
        persons = db_manager.get_all_persons(active_only=active_only)
        return [PersonResponse(**person.__dict__) for person in persons]
    except Exception as e:
        logger.error(f"Error getting persons: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.get("/persons/{person_id}", response_model=PersonResponse)
async def get_person(person_id: str):
    """Get person by ID"""
    try:
        person = db_manager.get_person(person_id)
        if not person:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Person not found"
            )
        return PersonResponse(**person.__dict__)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting person {person_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.put("/persons/{person_id}", response_model=PersonResponse)
async def update_person(person_id: str, person_update: PersonUpdate):
    """Update person information"""
    try:
        update_data = {k: v for k, v in person_update.dict().items() if v is not None}
        updated_person = db_manager.update_person(person_id, update_data)
        
        if not updated_person:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Person not found"
            )
        
        return PersonResponse(**updated_person.__dict__)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating person {person_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.delete("/persons/{person_id}")
async def delete_person(person_id: str):
    """Delete person"""
    try:
        success = db_manager.delete_person(person_id)
        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Person not found"
            )
        
        # Remove from face recognition system
        face_system.remove_known_face(person_id)
        
        # Delete embeddings
        embedding_manager.delete_embeddings_by_person(person_id)
        
        return {"message": "Person deleted successfully"}
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting person {person_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

# Face registration endpoints
@app.post("/persons/{person_id}/faces")
async def add_person_face(
    person_id: str,
    file: UploadFile = File(...),
    is_primary: bool = Form(False)
):
    """Add face image for a person"""
    try:
        # Check if person exists
        person = db_manager.get_person(person_id)
        if not person:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Person not found"
            )
        
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File must be an image"
            )
        
        # Save uploaded file
        file_path = save_uploaded_file(file, f"{UPLOAD_DIR}/faces")
        
        # Load image
        image = load_image(file_path)
        if image is None:
            os.remove(file_path)  # Clean up
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not process image"
            )
        
        # Add face to recognition system
        success = face_system.add_known_face(person_id, person.name, image)
        
        if not success:
            os.remove(file_path)  # Clean up
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No faces detected in image or failed to process"
            )
        
        # Get the encoding that was just added
        if person_id in face_system.known_faces:
            latest_encoding = face_system.known_faces[person_id]['encodings'][-1]
            
            # Store embedding in MongoDB
            embedding_id = embedding_manager.store_embedding(
                person_id, 
                latest_encoding,
                {"source": "upload", "filename": file.filename}
            )
            
            # Add face image record to database
            image_data = {
                "person_id": person_id,
                "image_path": file_path,
                "embedding_id": embedding_id,
                "is_primary": is_primary
            }
            
            face_image = db_manager.add_face_image(image_data)
            
            return {
                "message": "Face added successfully",
                "image_id": face_image.id,
                "image_path": file_path,
                "embedding_id": embedding_id
            }
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store face data"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error adding face for person {person_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.get("/persons/{person_id}/faces")
async def get_person_faces(person_id: str):
    """Get all faces for a person"""
    try:
        person = db_manager.get_person(person_id)
        if not person:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Person not found"
            )
        
        face_images = db_manager.get_face_images(person_id)
        
        return {
            "person_id": person_id,
            "person_name": person.name,
            "faces": [
                {
                    "id": face.id,
                    "image_path": face.image_path,
                    "image_url": f"/uploads/faces/{os.path.basename(face.image_path)}",
                    "is_primary": face.is_primary,
                    "created_at": face.created_at
                }
                for face in face_images
            ]
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting faces for person {person_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

# Face recognition endpoints
@app.post("/recognize", response_model=RecognitionResponse)
async def recognize_faces(
    file: UploadFile = File(...),
    threshold: float = Form(0.6),
    save_result: bool = Form(True)
):
    """Recognize faces in uploaded image"""
    start_time = datetime.utcnow()
    
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File must be an image"
            )
        
        # Save uploaded file
        file_path = save_uploaded_file(file, f"{UPLOAD_DIR}/recognition")
        
        # Load image
        image = load_image(file_path)
        if image is None:
            os.remove(file_path)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not process image"
            )
        
        # Perform face recognition
        results = face_system.recognize_faces(image, threshold=threshold)
        
        # Draw bounding boxes and save result image if requested
        result_image_url = None
        if save_result and results:
            annotated_image = draw_face_boxes(image, results)
            result_filename = f"result_{uuid.uuid4()}.jpg"
            result_path = os.path.join(f"{UPLOAD_DIR}/recognition", result_filename)
            cv2.imwrite(result_path, annotated_image)
            result_image_url = f"/uploads/recognition/{result_filename}"
        
        # Log recognition events
        for result in results:
            log_data = {
                "person_id": result['person_id'] if result['match'] else None,
                "confidence_score": result['confidence'],
                "distance": result.get('distance'),
                "image_path": file_path,
                "bbox_x": result['bbox'][0],
                "bbox_y": result['bbox'][1],
                "bbox_width": result['bbox'][2],
                "bbox_height": result['bbox'][3],
                "is_match": result['match'],
                "source": "upload"
            }
            db_manager.log_recognition(log_data)
        
        processing_time = (datetime.utcnow() - start_time).total_seconds()
        
        return RecognitionResponse(
            results=[
                RecognitionResult(
                    bbox=[int(x) for x in result['bbox']],
                    confidence=float(result['confidence']),
                    person_id=result['person_id'],
                    name=result['name'],
                    distance=float(result['distance']) if result['distance'] else None,
                    match=result['match']
                )
                for result in results
            ],
            image_url=result_image_url,
            processing_time=processing_time,
            faces_detected=len(results)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in face recognition: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.get("/recognize/logs")
async def get_recognition_logs(
    person_id: Optional[str] = None,
    limit: int = 100
):
    """Get recognition logs"""
    try:
        logs = db_manager.get_recognition_logs(person_id=person_id, limit=limit)
        
        return {
            "logs": [
                {
                    "id": log.id,
                    "person_id": log.person_id,
                    "confidence_score": log.confidence_score,
                    "distance": log.distance,
                    "recognition_time": log.recognition_time,
                    "is_match": log.is_match,
                    "source": log.source,
                    "bbox": {
                        "x": log.bbox_x,
                        "y": log.bbox_y,
                        "width": log.bbox_width,
                        "height": log.bbox_height
                    } if log.bbox_x is not None else None
                }
                for log in logs
            ],
            "total": len(logs)
        }
        
    except Exception as e:
        logger.error(f"Error getting recognition logs: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

@app.get("/system/stats")
async def get_system_stats():
    """Get system statistics"""
    try:
        persons = db_manager.get_all_persons()
        recent_logs = db_manager.get_recognition_logs(limit=100)
        
        # Calculate success rate
        successful_matches = sum(1 for log in recent_logs if log.is_match)
        success_rate = (successful_matches / len(recent_logs)) * 100 if recent_logs else 0
        
        return {
            "total_persons": len(persons),
            "known_faces": face_system.get_known_faces_count(),
            "recent_recognitions": len(recent_logs),
            "success_rate": round(success_rate, 2),
            "system_uptime": datetime.utcnow(),
            "detection_method": face_system.detector.method,
            "encoding_method": face_system.encoder.model_type
        }
        
    except Exception as e:
        logger.error(f"Error getting system stats: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )

# Run the application
if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", 8000))
    debug = os.getenv("DEBUG", "True").lower() == "true"
    
    uvicorn.run(
        "backend.api.main:app",
        host=host,
        port=port,
        reload=debug,
        log_level="info"
    )
