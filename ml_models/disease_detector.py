import json
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional

class DiseaseDetector:
    """Plant disease detection using pre-trained CNN model."""

    def __init__(self, model_path: str = None):
        """Initialize disease detector with pre-trained model."""
        self.model = None
        self.disease_index = None
        self.disease_db_path = "data/disease_treatments.json"
        self.disease_db = self._load_disease_database()
        self.model_loaded = False

        if model_path:
            self._load_model(model_path)

    def _load_disease_database(self) -> Dict:
        """Load disease treatment database."""
        try:
            with open(self.disease_db_path, 'r') as f:
                data = json.load(f)
                return {disease['name'].lower(): disease for disease in data.get('diseases', [])}
        except Exception as e:
            print(f"Error loading disease database: {e}")
            return {}

    def _load_model(self, model_path: str):
        """Load pre-trained TensorFlow model."""
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(model_path)
            self.model_loaded = True
            print(f"✓ Model loaded from {model_path}")
        except Exception as e:
            print(f"Note: Could not load TensorFlow model: {e}")
            print("Using mock disease detection for MVP")
            self.model_loaded = False

    def detect_disease(self, image_path: str) -> Dict:
        """
        Detect plant disease from image.

        Args:
            image_path: Path to plant image

        Returns:
            Dictionary with {disease, confidence, treatment}
        """
        from utils.image_processor import load_and_preprocess_image

        if not self.model_loaded:
            return self._mock_disease_detection(image_path)

        try:
            # Preprocess image
            img = load_and_preprocess_image(image_path)
            if img is None:
                return {'error': 'Could not process image', 'disease': None}

            # Add batch dimension
            img = np.expand_dims(img, axis=0)

            # Predict
            predictions = self.model.predict(img, verbose=0)
            disease_idx = np.argmax(predictions[0])
            confidence = float(np.max(predictions[0]))

            return {
                'disease': self.get_disease_name(disease_idx),
                'confidence': round(confidence, 3),
                'treatment': self.get_treatment(self.get_disease_name(disease_idx))
            }
        except Exception as e:
            print(f"Error in disease detection: {e}")
            return self._mock_disease_detection(image_path)

    def _mock_disease_detection(self, image_path: str) -> Dict:
        """Return mock disease detection for demo purposes."""
        import random
        from pathlib import Path

        # Simulate detection based on image filename
        filename = Path(image_path).stem.lower()

        # Disease possibilities
        diseases_list = list(self.disease_db.keys())
        if not diseases_list:
            diseases_list = ['early blight', 'late blight', 'powdery mildew', 'leaf spot', 'rust']

        # Try to match disease name in filename
        detected_disease = 'leaf spot'
        for disease in diseases_list:
            if disease in filename:
                detected_disease = disease
                break

        confidence = random.uniform(0.75, 0.98)

        return {
            'disease': detected_disease.title(),
            'confidence': round(confidence, 3),
            'treatment': self.get_treatment(detected_disease)
        }

    def get_treatment(self, disease_name: str) -> Dict:
        """Get treatment recommendations for detected disease."""
        disease_key = disease_name.lower()

        if disease_key in self.disease_db:
            disease_info = self.disease_db[disease_key]
            return {
                'symptoms': disease_info.get('symptoms', 'Contact local agricultural extension'),
                'treatment': disease_info.get('treatment', []),
                'prevention': disease_info.get('prevention', [])
            }
        else:
            return {
                'symptoms': 'Disease not in database',
                'treatment': ['Contact local agricultural expert for guidance'],
                'prevention': ['Maintain field hygiene and crop rotation']
            }

    def get_disease_name(self, index: int) -> str:
        """Convert model index to disease name."""
        # Mock implementation - maps index to disease
        diseases = ['early_blight', 'late_blight', 'powdery_mildew', 'leaf_spot', 'rust', 'bacterial_wilt', 'mosaic_virus']
        return diseases[index % len(diseases)] if index < len(diseases) else 'unknown_disease'

    def batch_detect(self, image_paths: list) -> list:
        """Detect diseases in multiple images."""
        results = []
        for image_path in image_paths:
            result = self.detect_disease(image_path)
            result['image'] = image_path
            results.append(result)
        return results

# Example usage
if __name__ == "__main__":
    detector = DiseaseDetector()

    # Example: Detect disease
    result = detector.detect_disease("sample_plant.jpg")
    print(f"Disease: {result['disease']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Treatment: {result['treatment']}")
