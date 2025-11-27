import numpy as np
from typing import Dict, List, Tuple
from sklearn.metrics import roc_curve
from global_feature_model import GlobalFeatureExtractor, UserEmbeddingClassifier


class EmbeddingBasedAuthenticator:
    """
    Authentication system using global feature extractor + per-user classifiers.
    
    Process:
    1. Global model extracts embeddings from raw features
    2. Per-user lightweight classifiers distinguish user from impostors
    """
    
    def __init__(self, global_extractor: GlobalFeatureExtractor):
        """
        Args:
            global_extractor: Pre-trained global feature extractor
        """
        self.global_extractor = global_extractor
        self.user_classifiers = {}
        self.user_embeddings_cache = {}
        
    def train_user_classifiers(self, X: np.ndarray, y: np.ndarray, 
                              user_labels: List[str], classifier_type: str = 'svm'):
        """
        Train per-user classifiers on behavioral embeddings.
        
        Args:
            X: Raw feature matrix
            y: User labels
            user_labels: Session labels
            classifier_type: Type of classifier for each user
        """
        print("\nTraining per-user classifiers on embeddings...")
        
        # Extract embeddings for all data
        print("Extracting embeddings from global model...")
        embeddings = self.global_extractor.extract_embeddings(X)
        print(f"Embeddings shape: {embeddings.shape}")
        
        unique_users = np.unique(y)
        
        for user_id in unique_users:
            print(f"\nTraining classifier for user: {user_id}")
            
            # Get user's data
            user_indices = y == user_id
            user_embeddings = embeddings[user_indices]
            
            if len(user_embeddings) < 10:
                print(f"  Insufficient data for user {user_id}, skipping")
                continue
            
            # Split into train/test
            n_train = len(user_embeddings) // 2
            train_embeddings = user_embeddings[:n_train]
            
            # Get impostor data (sample from other users)
            impostor_indices = y != user_id
            impostor_embeddings = embeddings[impostor_indices]
            
            # Sample impostor data (use subset for efficiency)
            n_impostor = min(len(impostor_embeddings), len(train_embeddings) * 2)
            impostor_sample = impostor_embeddings[
                np.random.choice(len(impostor_embeddings), n_impostor, replace=False)
            ]
            
            # Train user classifier
            classifier = UserEmbeddingClassifier(classifier_type=classifier_type)
            classifier.train(user_id, train_embeddings, impostor_sample)
            
            self.user_classifiers[user_id] = classifier
            
            # Cache embeddings for evaluation
            self.user_embeddings_cache[user_id] = {
                'train': train_embeddings,
                'test': user_embeddings[n_train:],
                'all': user_embeddings
            }
            
            print(f"  Trained {classifier_type} classifier with "
                  f"{len(train_embeddings)} genuine and {len(impostor_sample)} impostor samples")
        
        print(f"\nTrained classifiers for {len(self.user_classifiers)} users")
    
    def authenticate(self, user_id: str, features: np.ndarray) -> Tuple[bool, float]:
        """
        Authenticate a user given their raw features.
        
        Args:
            user_id: Target user ID
            features: Raw feature vector
            
        Returns:
            (is_authentic, confidence_score)
        """
        if user_id not in self.user_classifiers:
            return False, 0.0
        
        # Extract embedding
        embedding = self.global_extractor.extract_embeddings(features.reshape(1, -1))
        
        # Classify
        is_genuine, confidence = self.user_classifiers[user_id].predict(embedding[0])
        
        return is_genuine, confidence
    
    def evaluate_performance(self, X: np.ndarray, y: np.ndarray, 
                           user_labels: List[str]) -> Dict:
        """
        Evaluate authentication performance on test data.
        
        Returns:
            Dictionary with performance metrics
        """
        print("\nEvaluating embedding-based authentication...")
        
        results = {
            'user_metrics': {},
            'genuine_scores': [],
            'impostor_scores': [],
            'per_user_eer': {}
        }
        
        # Extract embeddings once
        embeddings = self.global_extractor.extract_embeddings(X)
        
        for user_id in self.user_classifiers.keys():
            print(f"Evaluating user: {user_id}")
            
            # Get test embeddings
            test_embeddings = self.user_embeddings_cache[user_id]['test']
            
            if len(test_embeddings) == 0:
                continue
            
            # Test on genuine samples
            genuine_scores = []
            for embedding in test_embeddings:
                is_genuine, confidence = self.user_classifiers[user_id].predict(embedding)
                genuine_scores.append(confidence)
                results['genuine_scores'].append(confidence)
            
            # Test on impostor samples (other users)
            impostor_scores = []
            for other_user_id in self.user_classifiers.keys():
                if other_user_id != user_id:
                    other_test = self.user_embeddings_cache[other_user_id]['test']
                    
                    # Sample a few impostor attempts
                    n_samples = min(5, len(other_test))
                    for i in range(n_samples):
                        is_genuine, confidence = self.user_classifiers[user_id].predict(other_test[i])
                        impostor_scores.append(confidence)
                        results['impostor_scores'].append(confidence)
            
            # Calculate per-user metrics
            if len(genuine_scores) > 0 and len(impostor_scores) > 0:
                user_eer = self._calculate_eer(genuine_scores, impostor_scores)
                results['per_user_eer'][user_id] = user_eer
                
                results['user_metrics'][user_id] = {
                    'genuine_scores': genuine_scores,
                    'impostor_scores': impostor_scores,
                    'eer': user_eer,
                    'avg_genuine': np.mean(genuine_scores),
                    'avg_impostor': np.mean(impostor_scores)
                }
        
        # Calculate overall EER
        if len(results['genuine_scores']) > 0 and len(results['impostor_scores']) > 0:
            results['overall_eer'] = self._calculate_eer(
                results['genuine_scores'], 
                results['impostor_scores']
            )
        else:
            results['overall_eer'] = 1.0
        
        # Calculate average metrics
        results['avg_genuine_score'] = np.mean(results['genuine_scores']) if results['genuine_scores'] else 0
        results['avg_impostor_score'] = np.mean(results['impostor_scores']) if results['impostor_scores'] else 0
        results['num_users'] = len(self.user_classifiers)
        
        return results
    
    def _calculate_eer(self, genuine_scores: List[float], 
                      impostor_scores: List[float]) -> float:
        """Calculate Equal Error Rate"""
        y_true = [1] * len(genuine_scores) + [0] * len(impostor_scores)
        y_scores = genuine_scores + impostor_scores
        
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        
        fnr = 1 - tpr
        eer_idx = np.nanargmin(np.absolute((fnr - fpr)))
        eer = fpr[eer_idx]
        
        return eer
    
    def compare_with_baseline(self, baseline_results: Dict) -> Dict:
        """
        Compare embedding-based approach with baseline results.
        
        Args:
            baseline_results: Results from traditional authenticator
            
        Returns:
            Comparison metrics
        """
        embedding_eer = self.evaluate_performance(
            self.global_extractor.extract_embeddings(X),
            y,
            user_labels
        )['overall_eer']
        
        baseline_eer = baseline_results.get('eer', 1.0)
        
        improvement = ((baseline_eer - embedding_eer) / baseline_eer) * 100
        
        return {
            'baseline_eer': baseline_eer,
            'embedding_eer': embedding_eer,
            'improvement_percent': improvement,
            'is_better': embedding_eer < baseline_eer
        }