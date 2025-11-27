import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from typing import Dict, Tuple


class GlobalFeatureExtractor:
    """
    Pre-trained global model that acts as a frozen feature extractor.
    Generates high-dimensional behavioral embeddings for users.
    """
    
    def __init__(self, embedding_dim: int = 128, model_type: str = 'mlp'):
        """
        Args:
            embedding_dim: Dimension of the output embedding
            model_type: Type of model ('mlp' or 'rf')
        """
        self.embedding_dim = embedding_dim
        self.model_type = model_type
        self.model = None
        self.is_trained = False
        
        if model_type == 'mlp':
            # Multi-layer perceptron as feature extractor
            self.model = MLPClassifier(
                hidden_layer_sizes=(256, 128, embedding_dim),
                activation='relu',
                max_iter=100,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=42
            )
        elif model_type == 'rf':
            # Random Forest as feature extractor
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=20,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}")
    
    def train_global_model(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Train the global model on all users' data.
        This creates a general behavioral model.
        
        Args:
            X_train: Feature matrix (n_samples, n_features)
            y_train: User labels (n_samples,)
        """
        print(f"Training global {self.model_type.upper()} model...")
        print(f"Training samples: {X_train.shape[0]}, Features: {X_train.shape[1]}")
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        print(f"Global model trained successfully")
        
        # Print training accuracy
        train_acc = self.model.score(X_train, y_train)
        print(f"Global model training accuracy: {train_acc:.4f}")
    
    def extract_embeddings(self, X: np.ndarray) -> np.ndarray:
        """
        Extract behavioral embeddings using the frozen global model.
        
        For MLP: Use activations from the last hidden layer
        For RF: Use leaf indices as embeddings
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            Embeddings (n_samples, embedding_dim)
        """
        if not self.is_trained:
            raise ValueError("Global model must be trained before extracting embeddings")
        
        if self.model_type == 'mlp':
            # Extract embeddings from the last hidden layer
            embeddings = self._extract_mlp_embeddings(X)
        elif self.model_type == 'rf':
            # Extract embeddings from leaf nodes
            embeddings = self._extract_rf_embeddings(X)
        
        return embeddings
    
    def _extract_mlp_embeddings(self, X: np.ndarray) -> np.ndarray:
        """Extract embeddings from MLP's penultimate layer"""
        # Feed forward through all layers except the output layer
        hidden = X
        for i in range(len(self.model.coefs_) - 1):
            hidden = np.dot(hidden, self.model.coefs_[i]) + self.model.intercepts_[i]
            hidden = np.maximum(0, hidden)  # ReLU activation
        
        return hidden
    
    def _extract_rf_embeddings(self, X: np.ndarray) -> np.ndarray:
        """Extract embeddings from Random Forest leaf indices"""
        # Get leaf indices for each tree
        leaf_indices = self.model.apply(X)  # Shape: (n_samples, n_estimators)
        
        # Convert to one-hot encoding or use as-is
        # For simplicity, we'll use the leaf indices directly
        # You can also create a more sophisticated embedding
        
        # Normalize leaf indices to [0, 1] range per tree
        embeddings = leaf_indices.astype(float)
        for i in range(embeddings.shape[1]):
            max_leaf = embeddings[:, i].max()
            if max_leaf > 0:
                embeddings[:, i] = embeddings[:, i] / max_leaf
        
        return embeddings
    
    def save_model(self, path: str):
        """Save the trained global model"""
        model_data = {
            'model': self.model,
            'embedding_dim': self.embedding_dim,
            'model_type': self.model_type,
            'is_trained': self.is_trained
        }
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Global model saved to {path}")
    
    def load_model(self, path: str):
        """Load a pre-trained global model"""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.embedding_dim = model_data['embedding_dim']
        self.model_type = model_data['model_type']
        self.is_trained = model_data['is_trained']
        
        print(f"Global model loaded from {path}")


class UserEmbeddingClassifier:
    """
    Lightweight per-user classifier that works on embeddings.
    Distinguishes target user from others.
    """
    
    def __init__(self, classifier_type: str = 'svm'):
        """
        Args:
            classifier_type: Type of classifier ('svm', 'rf', or 'mlp')
        """
        self.classifier_type = classifier_type
        self.classifier = None
        self.user_id = None
        
    def train(self, user_id: str, user_embeddings: np.ndarray, 
              impostor_embeddings: np.ndarray):
        """
        Train a binary classifier to distinguish user from impostors.
        
        Args:
            user_id: Target user ID
            user_embeddings: Embeddings from target user (n_genuine, embedding_dim)
            impostor_embeddings: Embeddings from other users (n_impostor, embedding_dim)
        """
        self.user_id = user_id
        
        # Create binary labels (1 for genuine, 0 for impostor)
        X_train = np.vstack([user_embeddings, impostor_embeddings])
        y_train = np.array([1] * len(user_embeddings) + [0] * len(impostor_embeddings))
        
        # Train classifier
        if self.classifier_type == 'svm':
            from sklearn.svm import SVC
            self.classifier = SVC(kernel='rbf', probability=True, random_state=42)
        elif self.classifier_type == 'rf':
            from sklearn.ensemble import RandomForestClassifier
            self.classifier = RandomForestClassifier(n_estimators=50, random_state=42)
        elif self.classifier_type == 'mlp':
            from sklearn.neural_network import MLPClassifier
            self.classifier = MLPClassifier(hidden_layer_sizes=(64, 32), 
                                           max_iter=200, random_state=42)
        
        self.classifier.fit(X_train, y_train)
    
    def predict(self, embedding: np.ndarray) -> Tuple[bool, float]:
        """
        Predict if the embedding belongs to the target user.
        
        Args:
            embedding: Behavioral embedding (embedding_dim,)
            
        Returns:
            (is_genuine, confidence_score)
        """
        if self.classifier is None:
            raise ValueError("Classifier must be trained first")
        
        embedding = embedding.reshape(1, -1)
        prediction = self.classifier.predict(embedding)[0]
        
        # Get confidence score
        if hasattr(self.classifier, 'predict_proba'):
            confidence = self.classifier.predict_proba(embedding)[0][1]
        else:
            confidence = float(prediction)
        
        return bool(prediction), confidence
    
    def evaluate(self, user_embeddings: np.ndarray, 
                impostor_embeddings: np.ndarray) -> Dict:
        """
        Evaluate classifier performance.
        
        Returns:
            Dictionary with accuracy, precision, recall, f1
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        X_test = np.vstack([user_embeddings, impostor_embeddings])
        y_test = np.array([1] * len(user_embeddings) + [0] * len(impostor_embeddings))
        
        y_pred = self.classifier.predict(X_test)
        
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0)
        }