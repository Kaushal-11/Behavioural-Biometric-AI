import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_curve
from typing import Dict, List, Tuple


class HMOGAuthenticator:
    """Traditional authentication system using HMOG features with One-Class SVM"""
    
    def __init__(self):
        self.verifiers = {}
        self.thresholds = {}
        
    def train_user_verifiers(self, X: np.ndarray, y: np.ndarray, user_labels: List[str]):
        """Train one-class SVM verifiers for each user"""
        unique_users = np.unique(y)
        
        for user_id in unique_users:
            user_indices = y == user_id
            user_data = X[user_indices]
            
            if len(user_data) >= 10:
                n_train = len(user_data) // 2
                train_data = user_data[:n_train]
                
                if len(train_data) >= 5:
                    svm = OneClassSVM(kernel='rbf', gamma='scale', nu=0.1)
                    svm.fit(train_data)
                    
                    self.verifiers[user_id] = svm
                    
                    train_scores = svm.decision_function(train_data)
                    self.thresholds[user_id] = np.percentile(train_scores, 10)
        
        print(f"Trained verifiers for {len(self.verifiers)} users")
    
    def authenticate(self, user_id: str, features: np.ndarray) -> Tuple[bool, float]:
        """Authenticate a user given their features"""
        if user_id not in self.verifiers:
            return False, 0.0
        
        verifier = self.verifiers[user_id]
        threshold = self.thresholds[user_id]
        
        score = verifier.decision_function(features.reshape(1, -1))[0]
        is_authentic = score >= threshold
        
        return is_authentic, score
    
    def evaluate_performance(self, X: np.ndarray, y: np.ndarray, user_labels: List[str]) -> Dict:
        """Evaluate authentication performance"""
        results = {
            'user_scores': {},
            'genuine_scores': [],
            'impostor_scores': [],
            'user_errors': {}
        }
        
        for user_id in self.verifiers.keys():
            user_indices = y == user_id
            user_data = X[user_indices]
            
            n_train = len(user_data) // 2
            test_data = user_data[n_train:]
            
            if len(test_data) > 0:
                genuine_scores = []
                for test_sample in test_data:
                    _, score = self.authenticate(user_id, test_sample)
                    genuine_scores.append(score)
                    results['genuine_scores'].append(score)
                
                impostor_scores = []
                for other_user_id in self.verifiers.keys():
                    if other_user_id != user_id:
                        other_indices = y == other_user_id
                        other_data = X[other_indices]
                        
                        sample_size = min(5, len(other_data))
                        for i in range(sample_size):
                            _, score = self.authenticate(user_id, other_data[i])
                            impostor_scores.append(score)
                            results['impostor_scores'].append(score)
                
                results['user_scores'][user_id] = {
                    'genuine': genuine_scores,
                    'impostor': impostor_scores
                }
        
        if len(results['genuine_scores']) > 0 and len(results['impostor_scores']) > 0:
            results['eer'] = self._calculate_eer(results['genuine_scores'], results['impostor_scores'])
        else:
            results['eer'] = 1.0
        
        return results
    
    def _calculate_eer(self, genuine_scores: List[float], impostor_scores: List[float]) -> float:
        """Calculate Equal Error Rate"""
        y_true = [1] * len(genuine_scores) + [0] * len(impostor_scores)
        y_scores = genuine_scores + impostor_scores
        
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        
        fnr = 1 - tpr
        eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
        eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
        
        return eer