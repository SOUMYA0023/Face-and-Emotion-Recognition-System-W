import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SimpleFaceDetector:
    """Simple face detection using OpenCV Haar Cascades"""
    
    def __init__(self):
        # Initialize Haar Cascade for face detection
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            raise RuntimeError("Could not load Haar cascade for face detection")
            
        logger.info("SimpleFaceDetector initialized with Haar cascades")
    
    def detect_faces(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Detect faces in image and return bounding boxes"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        results = []
        for (x, y, w, h) in faces:
            results.append({
                'bbox': (x, y, w, h),
                'confidence': 1.0,  # Haar doesn't provide confidence
                'center': (x + w//2, y + h//2)
            })
        
        return results


class SimpleFaceEncoder:
    """Simple face encoding using basic image features"""
    
    def __init__(self):
        self.feature_size = 128  # Size of our feature vector
        logger.info("SimpleFaceEncoder initialized")
    
    def encode_face(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """Extract simple features from face region"""
        x, y, w, h = bbox
        
        # Extract face region
        face_roi = image[y:y+h, x:x+w]
        if face_roi.size == 0:
            return np.array([])
        
        # Convert to grayscale
        if len(face_roi.shape) == 3:
            face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        else:
            face_gray = face_roi
        
        # Resize to standard size
        face_resized = cv2.resize(face_gray, (64, 64))
        
        # Create simple features
        features = []
        
        # 1. Histogram features
        hist = cv2.calcHist([face_resized], [0], None, [32], [0, 256])
        features.extend(hist.flatten())
        
        # 2. Local Binary Pattern-like features
        lbp_features = self._compute_lbp_features(face_resized)
        features.extend(lbp_features)
        
        # 3. Basic statistical features
        stats = [
            np.mean(face_resized),
            np.std(face_resized),
            np.max(face_resized),
            np.min(face_resized)
        ]
        features.extend(stats)
        
        # Normalize and resize to target size
        features = np.array(features)
        if len(features) > self.feature_size:
            features = features[:self.feature_size]
        elif len(features) < self.feature_size:
            features = np.pad(features, (0, self.feature_size - len(features)))
        
        # Normalize
        if np.std(features) > 0:
            features = (features - np.mean(features)) / np.std(features)
        
        return features
    
    def _compute_lbp_features(self, image: np.ndarray) -> List[float]:
        """Compute Local Binary Pattern-like features"""
        h, w = image.shape
        features = []
        
        # Sample points in a grid
        for i in range(2, h-2, 4):
            for j in range(2, w-2, 4):
                center = image[i, j]
                
                # Compare with 8 neighbors
                neighbors = [
                    image[i-1, j-1], image[i-1, j], image[i-1, j+1],
                    image[i, j+1], image[i+1, j+1], image[i+1, j],
                    image[i+1, j-1], image[i, j-1]
                ]
                
                # Create binary pattern
                pattern = 0
                for k, neighbor in enumerate(neighbors):
                    if neighbor >= center:
                        pattern |= (1 << k)
                
                features.append(pattern)
        
        return features[:32]  # Limit number of features


class SimpleFaceRecognitionSystem:
    """Simple face recognition system using basic computer vision"""
    
    def __init__(self):
        self.detector = SimpleFaceDetector()
        self.encoder = SimpleFaceEncoder()
        self.known_faces = {}  # {person_id: {'name': str, 'encodings': [np.ndarray]}}
        logger.info("SimpleFaceRecognitionSystem initialized")
    
    def add_known_face(self, person_id: str, name: str, image: np.ndarray) -> bool:
        """Add a known face to the system"""
        try:
            # Detect faces
            faces = self.detector.detect_faces(image)
            
            if not faces:
                logger.warning(f"No faces detected in image for {name}")
                return False
            
            # Use the first detected face
            face = faces[0]
            bbox = face['bbox']
            
            # Extract encoding
            encoding = self.encoder.encode_face(image, bbox)
            
            if len(encoding) == 0:
                logger.warning(f"Failed to encode face for {name}")
                return False
            
            # Store the face
            if person_id not in self.known_faces:
                self.known_faces[person_id] = {
                    'name': name,
                    'encodings': []
                }
            
            self.known_faces[person_id]['encodings'].append(encoding)
            logger.info(f"Added face for {name} (ID: {person_id})")
            return True
            
        except Exception as e:
            logger.error(f"Error adding known face for {name}: {str(e)}")
            return False
    
    def recognize_faces(self, image: np.ndarray, threshold: float = 0.8) -> List[Dict[str, Any]]:
        """Recognize faces in the given image"""
        results = []
        
        try:
            # Detect faces
            faces = self.detector.detect_faces(image)
            
            for face in faces:
                bbox = face['bbox']
                confidence = face['confidence']
                
                # Extract encoding
                encoding = self.encoder.encode_face(image, bbox)
                
                if len(encoding) == 0:
                    continue
                
                # Find best match
                best_match = None
                best_similarity = 0.0
                
                for person_id, person_data in self.known_faces.items():
                    for known_encoding in person_data['encodings']:
                        # Calculate cosine similarity
                        similarity = self._cosine_similarity(encoding, known_encoding)
                        
                        if similarity > best_similarity:
                            best_similarity = similarity
                            best_match = {
                                'person_id': person_id,
                                'name': person_data['name'],
                                'similarity': similarity
                            }
                
                # Determine if it's a match
                if best_match and best_similarity > threshold:
                    results.append({
                        'bbox': bbox,
                        'confidence': confidence,
                        'person_id': best_match['person_id'],
                        'name': best_match['name'],
                        'distance': 1.0 - best_similarity,  # Convert similarity to distance
                        'match': True
                    })
                else:
                    results.append({
                        'bbox': bbox,
                        'confidence': confidence,
                        'person_id': None,
                        'name': 'Unknown',
                        'distance': 1.0 - best_similarity if best_match else None,
                        'match': False
                    })
                    
        except Exception as e:
            logger.error(f"Error recognizing faces: {str(e)}")
            
        return results
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors"""
        try:
            dot_product = np.dot(a, b)
            norm_a = np.linalg.norm(a)
            norm_b = np.linalg.norm(b)
            
            if norm_a == 0 or norm_b == 0:
                return 0.0
            
            similarity = dot_product / (norm_a * norm_b)
            return max(0.0, similarity)  # Ensure non-negative
        except Exception:
            return 0.0
    
    def get_known_faces_count(self) -> int:
        """Get the number of known faces"""
        return len(self.known_faces)
    
    def remove_known_face(self, person_id: str) -> bool:
        """Remove a known face from the system"""
        if person_id in self.known_faces:
            del self.known_faces[person_id]
            logger.info(f"Removed person with ID: {person_id}")
            return True
        return False


# Utility functions
def load_image(image_path: str) -> Optional[np.ndarray]:
    """Load image from file path"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"Could not load image: {image_path}")
            return None
        return image
    except Exception as e:
        logger.error(f"Error loading image {image_path}: {str(e)}")
        return None


def save_image(image: np.ndarray, path: str) -> bool:
    """Save image to file"""
    try:
        cv2.imwrite(path, image)
        return True
    except Exception as e:
        logger.error(f"Error saving image to {path}: {str(e)}")
        return False


def draw_face_boxes(image: np.ndarray, results: List[Dict[str, Any]]) -> np.ndarray:
    """Draw bounding boxes and labels on the image"""
    output_image = image.copy()
    
    for result in results:
        bbox = result['bbox']
        name = result['name']
        match = result['match']
        
        x, y, w, h = bbox
        
        # Choose color based on match
        color = (0, 255, 0) if match else (0, 0, 255)  # Green for known, red for unknown
        
        # Draw rectangle
        cv2.rectangle(output_image, (x, y), (x + w, y + h), color, 2)
        
        # Draw label
        label = f"{name}"
        if 'distance' in result and result['distance'] is not None:
            label += f" ({result['distance']:.2f})"
            
        cv2.putText(output_image, label, (x, y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return output_image
