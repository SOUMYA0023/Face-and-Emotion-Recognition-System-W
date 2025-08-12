from sqlalchemy import create_engine, Column, Integer, String, DateTime, Float, LargeBinary, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from datetime import datetime
from typing import List, Optional
import os
from dotenv import load_dotenv
import logging
import json
import numpy as np
from pymongo import MongoClient
import gridfs
from bson.objectid import ObjectId

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# SQLAlchemy setup
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///face_recognition.db")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# MongoDB setup for embeddings
MONGODB_URL = os.getenv("MONGODB_URL", "mongodb://localhost:27017/")
mongo_client = MongoClient(MONGODB_URL)
mongo_db = mongo_client.face_recognition_embeddings
embeddings_collection = mongo_db.embeddings
fs = gridfs.GridFS(mongo_db)


class Person(Base):
    """Person table for storing person information"""
    __tablename__ = "persons"
    
    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    email = Column(String, unique=True)
    phone = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    department = Column(String)
    position = Column(String)
    notes = Column(String)


class FaceImage(Base):
    """Face images table"""
    __tablename__ = "face_images"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    person_id = Column(String, nullable=False)
    image_path = Column(String, nullable=False)
    image_hash = Column(String)  # For duplicate detection
    bbox_x = Column(Integer)
    bbox_y = Column(Integer)
    bbox_width = Column(Integer)
    bbox_height = Column(Integer)
    confidence_score = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    embedding_id = Column(String)  # Reference to MongoDB embedding
    is_primary = Column(Boolean, default=False)


class RecognitionLog(Base):
    """Log table for face recognition events"""
    __tablename__ = "recognition_logs"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    person_id = Column(String)
    confidence_score = Column(Float)
    distance = Column(Float)
    recognition_time = Column(DateTime, default=datetime.utcnow)
    image_path = Column(String)
    bbox_x = Column(Integer)
    bbox_y = Column(Integer)
    bbox_width = Column(Integer)
    bbox_height = Column(Integer)
    is_match = Column(Boolean)
    source = Column(String)  # webcam, upload, etc.


class DatabaseManager:
    """Database operations manager"""
    
    def __init__(self):
        Base.metadata.create_all(bind=engine)
        
    def get_db(self) -> Session:
        """Get database session"""
        db = SessionLocal()
        try:
            return db
        except Exception:
            db.close()
            raise
    
    def close_db(self, db: Session):
        """Close database session"""
        db.close()
    
    # Person operations
    def create_person(self, person_data: dict) -> Person:
        """Create a new person"""
        db = self.get_db()
        try:
            person = Person(**person_data)
            db.add(person)
            db.commit()
            db.refresh(person)
            logger.info(f"Created person: {person.name} (ID: {person.id})")
            return person
        except Exception as e:
            db.rollback()
            logger.error(f"Error creating person: {str(e)}")
            raise
        finally:
            self.close_db(db)
    
    def get_person(self, person_id: str) -> Optional[Person]:
        """Get person by ID"""
        db = self.get_db()
        try:
            person = db.query(Person).filter(Person.id == person_id).first()
            return person
        except Exception as e:
            logger.error(f"Error getting person {person_id}: {str(e)}")
            return None
        finally:
            self.close_db(db)
    
    def get_all_persons(self, active_only: bool = True) -> List[Person]:
        """Get all persons"""
        db = self.get_db()
        try:
            query = db.query(Person)
            if active_only:
                query = query.filter(Person.is_active == True)
            return query.all()
        except Exception as e:
            logger.error(f"Error getting all persons: {str(e)}")
            return []
        finally:
            self.close_db(db)
    
    def update_person(self, person_id: str, update_data: dict) -> Optional[Person]:
        """Update person information"""
        db = self.get_db()
        try:
            person = db.query(Person).filter(Person.id == person_id).first()
            if person:
                for key, value in update_data.items():
                    setattr(person, key, value)
                person.updated_at = datetime.utcnow()
                db.commit()
                db.refresh(person)
                logger.info(f"Updated person: {person_id}")
                return person
            return None
        except Exception as e:
            db.rollback()
            logger.error(f"Error updating person {person_id}: {str(e)}")
            return None
        finally:
            self.close_db(db)
    
    def delete_person(self, person_id: str) -> bool:
        """Delete person (soft delete)"""
        db = self.get_db()
        try:
            person = db.query(Person).filter(Person.id == person_id).first()
            if person:
                person.is_active = False
                person.updated_at = datetime.utcnow()
                db.commit()
                logger.info(f"Deleted person: {person_id}")
                return True
            return False
        except Exception as e:
            db.rollback()
            logger.error(f"Error deleting person {person_id}: {str(e)}")
            return False
        finally:
            self.close_db(db)
    
    # Face image operations
    def add_face_image(self, image_data: dict) -> FaceImage:
        """Add face image record"""
        db = self.get_db()
        try:
            face_image = FaceImage(**image_data)
            db.add(face_image)
            db.commit()
            db.refresh(face_image)
            logger.info(f"Added face image for person: {image_data['person_id']}")
            return face_image
        except Exception as e:
            db.rollback()
            logger.error(f"Error adding face image: {str(e)}")
            raise
        finally:
            self.close_db(db)
    
    def get_face_images(self, person_id: str) -> List[FaceImage]:
        """Get face images for a person"""
        db = self.get_db()
        try:
            return db.query(FaceImage).filter(FaceImage.person_id == person_id).all()
        except Exception as e:
            logger.error(f"Error getting face images for {person_id}: {str(e)}")
            return []
        finally:
            self.close_db(db)
    
    def delete_face_image(self, image_id: int) -> bool:
        """Delete face image record"""
        db = self.get_db()
        try:
            face_image = db.query(FaceImage).filter(FaceImage.id == image_id).first()
            if face_image:
                # Also delete embedding from MongoDB
                if face_image.embedding_id:
                    self.delete_embedding(face_image.embedding_id)
                
                db.delete(face_image)
                db.commit()
                logger.info(f"Deleted face image: {image_id}")
                return True
            return False
        except Exception as e:
            db.rollback()
            logger.error(f"Error deleting face image {image_id}: {str(e)}")
            return False
        finally:
            self.close_db(db)
    
    # Recognition log operations
    def log_recognition(self, log_data: dict) -> RecognitionLog:
        """Log recognition event"""
        db = self.get_db()
        try:
            log_entry = RecognitionLog(**log_data)
            db.add(log_entry)
            db.commit()
            db.refresh(log_entry)
            return log_entry
        except Exception as e:
            db.rollback()
            logger.error(f"Error logging recognition: {str(e)}")
            raise
        finally:
            self.close_db(db)
    
    def get_recognition_logs(self, person_id: str = None, limit: int = 100) -> List[RecognitionLog]:
        """Get recognition logs"""
        db = self.get_db()
        try:
            query = db.query(RecognitionLog).order_by(RecognitionLog.recognition_time.desc())
            if person_id:
                query = query.filter(RecognitionLog.person_id == person_id)
            return query.limit(limit).all()
        except Exception as e:
            logger.error(f"Error getting recognition logs: {str(e)}")
            return []
        finally:
            self.close_db(db)


class EmbeddingManager:
    """MongoDB operations for face embeddings"""
    
    @staticmethod
    def store_embedding(person_id: str, embedding: np.ndarray, metadata: dict = None) -> str:
        """Store face embedding in MongoDB"""
        try:
            # Convert numpy array to list for JSON serialization
            embedding_data = {
                'person_id': person_id,
                'embedding': embedding.tolist(),
                'created_at': datetime.utcnow(),
                'metadata': metadata or {}
            }
            
            result = embeddings_collection.insert_one(embedding_data)
            logger.info(f"Stored embedding for person: {person_id}")
            return str(result.inserted_id)
        except Exception as e:
            logger.error(f"Error storing embedding: {str(e)}")
            raise
    
    @staticmethod
    def get_embedding(embedding_id: str) -> Optional[np.ndarray]:
        """Get face embedding by ID"""
        try:
            result = embeddings_collection.find_one({'_id': ObjectId(embedding_id)})
            if result:
                return np.array(result['embedding'])
            return None
        except Exception as e:
            logger.error(f"Error getting embedding {embedding_id}: {str(e)}")
            return None
    
    @staticmethod
    def get_embeddings_by_person(person_id: str) -> List[dict]:
        """Get all embeddings for a person"""
        try:
            results = embeddings_collection.find({'person_id': person_id})
            embeddings = []
            for result in results:
                embeddings.append({
                    'id': str(result['_id']),
                    'embedding': np.array(result['embedding']),
                    'metadata': result.get('metadata', {}),
                    'created_at': result['created_at']
                })
            return embeddings
        except Exception as e:
            logger.error(f"Error getting embeddings for person {person_id}: {str(e)}")
            return []
    
    @staticmethod
    def get_all_embeddings() -> List[dict]:
        """Get all embeddings"""
        try:
            results = embeddings_collection.find()
            embeddings = []
            for result in results:
                embeddings.append({
                    'id': str(result['_id']),
                    'person_id': result['person_id'],
                    'embedding': np.array(result['embedding']),
                    'metadata': result.get('metadata', {}),
                    'created_at': result['created_at']
                })
            return embeddings
        except Exception as e:
            logger.error(f"Error getting all embeddings: {str(e)}")
            return []
    
    @staticmethod
    def delete_embedding(embedding_id: str) -> bool:
        """Delete face embedding"""
        try:
            result = embeddings_collection.delete_one({'_id': ObjectId(embedding_id)})
            if result.deleted_count > 0:
                logger.info(f"Deleted embedding: {embedding_id}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error deleting embedding {embedding_id}: {str(e)}")
            return False
    
    @staticmethod
    def delete_embeddings_by_person(person_id: str) -> bool:
        """Delete all embeddings for a person"""
        try:
            result = embeddings_collection.delete_many({'person_id': person_id})
            logger.info(f"Deleted {result.deleted_count} embeddings for person: {person_id}")
            return True
        except Exception as e:
            logger.error(f"Error deleting embeddings for person {person_id}: {str(e)}")
            return False


# Initialize database manager
db_manager = DatabaseManager()
embedding_manager = EmbeddingManager()
