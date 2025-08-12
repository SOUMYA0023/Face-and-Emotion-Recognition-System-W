import cv2
import numpy as np
import dlib
from mtcnn import MTCNN
import face_recognition
from facenet_pytorch import MTCNN as MTCNN_torch, InceptionResnetV1
import torch
from typing import List, Tuple, Optional, Dict, Any
from PIL import Image
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FaceDetector:
    """Face detection using multiple algorithms"""
    
    def __init__(self, method: str = "mtcnn"):
        self.method = method
        if method == "mtcnn":
            self.detector = MTCNN()
        elif method == "haar":
            self.haar_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
        elif method == "dlib":
            self.detector = dlib.get_frontal_face_detector()
            
    def detect_faces(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Detect faces in image and return bounding boxes with confidence scores"""
        faces = []
        
        if self.method == "mtcnn":
            result = self.detector.detect_faces(image)
            for face in result:
                x, y, w, h = face['box']
                confidence = face['confidence']
                keypoints = face['keypoints']
                faces.append({
                    'bbox': (x, y, w, h),
                    'confidence': confidence,
                    'keypoints': keypoints
                })
                
        elif self.method == "haar":
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            detected = self.haar_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            for (x, y, w, h) in detected:
                faces.append({
                    'bbox': (x, y, w, h),
                    'confidence': 1.0,  # Haar doesn't provide confidence
                    'keypoints': None
                })
                
        elif self.method == "dlib":
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            detected = self.detector(gray)
            for face in detected:
                x, y, w, h = face.left(), face.top(), face.width(), face.height()
                faces.append({
                    'bbox': (x, y, w, h),
                    'confidence': 1.0,  # Dlib doesn't provide confidence
                    'keypoints': None
                })
                
        return faces


class FaceAligner:
    """Face alignment using facial landmarks"""
    
    def __init__(self):
        self.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
        self.face_detector = dlib.get_frontal_face_detector()
        
    def align_face(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """Align face using facial landmarks"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        x, y, w, h = bbox
        rect = dlib.rectangle(x, y, x + w, y + h)
        
        # Get facial landmarks
        landmarks = self.predictor(gray, rect)
        
        # Convert landmarks to numpy array
        points = np.array([(landmarks.part(i).x, landmarks.part(i).y) 
                          for i in range(68)])
        
        # Align face based on eye positions
        left_eye = points[36:42].mean(axis=0)
        right_eye = points[42:48].mean(axis=0)
        
        # Calculate angle
        dy = right_eye[1] - left_eye[1]
        dx = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dy, dx))
        
        # Get center point
        center = ((left_eye[0] + right_eye[0]) // 2, (left_eye[1] + right_eye[1]) // 2)
        
        # Rotate image
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        aligned = cv2.warpAffine(image, rotation_matrix, (image.shape[1], image.shape[0]))
        
        return aligned


class FaceEncoder:
    """Feature extraction using different models"""
    
    def __init__(self, model_type: str = "facenet"):
        self.model_type = model_type
        
        if model_type == "facenet":
            # Initialize FaceNet model
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.mtcnn = MTCNN_torch(image_size=160, margin=0, device=self.device)
            self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
            
    def encode_face(self, image: np.ndarray, bbox: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
        """Extract face embeddings"""
        
        if self.model_type == "facenet":
            # Convert to PIL Image
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            if bbox:
                x, y, w, h = bbox
                pil_image = pil_image.crop((x, y, x + w, y + h))
            
            # Extract face and get embedding
            face_tensor = self.mtcnn(pil_image)
            if face_tensor is not None:
                face_tensor = face_tensor.unsqueeze(0).to(self.device)
                with torch.no_grad():
                    embedding = self.resnet(face_tensor)
                return embedding.cpu().numpy().flatten()
            
        elif self.model_type == "face_recognition":
            # Use face_recognition library
            if bbox:
                x, y, w, h = bbox
                face_crop = image[y:y+h, x:x+w]
                encodings = face_recognition.face_encodings(face_crop)
            else:
                encodings = face_recognition.face_encodings(image)
            
            if encodings:
                return encodings[0]
                
        return np.array([])


class FaceRecognitionSystem:
    """Complete face recognition system"""
    
    def __init__(self, detection_method: str = "mtcnn", encoding_method: str = "facenet"):
        self.detector = FaceDetector(detection_method)
        self.aligner = FaceAligner()
        self.encoder = FaceEncoder(encoding_method)
        self.known_faces = {}  # {person_id: {'name': str, 'encodings': [np.ndarray]}}
        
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
            
            # Align face
            aligned_face = self.aligner.align_face(image, bbox)
            
            # Extract encoding
            encoding = self.encoder.encode_face(aligned_face, bbox)
            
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
    
    def recognize_faces(self, image: np.ndarray, threshold: float = 0.6) -> List[Dict[str, Any]]:
        """Recognize faces in the given image"""
        results = []
        
        try:
            # Detect faces
            faces = self.detector.detect_faces(image)
            
            for face in faces:
                bbox = face['bbox']
                confidence = face['confidence']
                
                # Align face
                aligned_face = self.aligner.align_face(image, bbox)
                
                # Extract encoding
                encoding = self.encoder.encode_face(aligned_face, bbox)
                
                if len(encoding) == 0:
                    continue
                
                # Find best match
                best_match = None
                best_distance = float('inf')
                
                for person_id, person_data in self.known_faces.items():
                    for known_encoding in person_data['encodings']:
                        # Calculate cosine similarity
                        distance = np.linalg.norm(encoding - known_encoding)
                        
                        if distance < best_distance:
                            best_distance = distance
                            best_match = {
                                'person_id': person_id,
                                'name': person_data['name'],
                                'distance': distance
                            }
                
                # Determine if it's a match
                if best_match and best_distance < threshold:
                    results.append({
                        'bbox': bbox,
                        'confidence': confidence,
                        'person_id': best_match['person_id'],
                        'name': best_match['name'],
                        'distance': best_distance,
                        'match': True
                    })
                else:
                    results.append({
                        'bbox': bbox,
                        'confidence': confidence,
                        'person_id': None,
                        'name': 'Unknown',
                        'distance': best_distance if best_match else None,
                        'match': False
                    })
                    
        except Exception as e:
            logger.error(f"Error recognizing faces: {str(e)}")
            
        return results
    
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
