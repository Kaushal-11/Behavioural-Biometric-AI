import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from typing import Dict, List, Tuple


class HMOGFeatureProcessor:
    """Process and prepare HMOG features for authentication"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.pca = PCA()
        self.feature_selector = SelectKBest(f_classif)
        self.feature_names = []
        
    def prepare_feature_matrix(self, hmog_features: Dict) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Prepare feature matrix from HMOG features"""
        X = []
        y = []
        user_labels = []
        
        for user_id, user_sessions in hmog_features.items():
            for session_name, session_features in user_sessions.items():
                for feature_vector in session_features:
                    feature_array = []
                    feature_names = []
                    
                    for key, value in feature_vector.items():
                        if isinstance(value, (int, float)) and not np.isnan(value):
                            feature_array.append(value)
                            feature_names.append(key)
                    
                    if len(feature_array) > 0:
                        X.append(feature_array)
                        y.append(user_id)
                        user_labels.append(f"{user_id}_{session_name}")
        
        if len(X) == 0:
            raise ValueError("No valid features extracted")
        
        max_len = max(len(x) for x in X)
        X_padded = []
        for x in X:
            if len(x) < max_len:
                x.extend([0] * (max_len - len(x)))
            X_padded.append(x[:max_len])
        
        self.feature_names = feature_names[:max_len]
        
        return np.array(X_padded), np.array(y), user_labels
    
    def feature_selection_and_transformation(self, X: np.ndarray, y: np.ndarray, 
                                           variance_threshold: float = 0.95) -> np.ndarray:
        """Apply feature selection and PCA transformation"""
        non_zero_var = np.var(X, axis=0) > 1e-6
        X_filtered = X[:, non_zero_var]
        
        if X_filtered.shape[1] > 10:
            k_best = min(50, X_filtered.shape[1])
            self.feature_selector.set_params(k=k_best)
            X_selected = self.feature_selector.fit_transform(X_filtered, y)
        else:
            X_selected = X_filtered
        
        self.pca.set_params(n_components=variance_threshold)
        X_transformed = self.pca.fit_transform(X_selected)
        
        print(f"Feature selection: {X.shape[1]} -> {X_selected.shape[1]} -> {X_transformed.shape[1]}")
        
        return X_transformed
    
    def scale_features(self, X: np.ndarray) -> np.ndarray:
        """Scale features using StandardScaler"""
        return self.scaler.fit_transform(X)