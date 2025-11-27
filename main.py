"""
HMOG Behavioral Biometrics Authentication System
Main orchestration script that runs both traditional and embedding-based approaches
"""

import os
import warnings
warnings.filterwarnings('ignore')

# Import all modules
from data_processor import HMOGDataProcessor
from feature_extractor import HMOGFeatureExtractor, KeystrokeFeatureExtractor
from feature_processor import HMOGFeatureProcessor
from authenticator import HMOGAuthenticator
from global_feature_model import GlobalFeatureExtractor
from embedding_authenticator import EmbeddingBasedAuthenticator
from visualization import ResultVisualizer


def main():
    """Main pipeline execution"""
    
    # ========================
    # CONFIGURATION
    # ========================
    DATA_DIRECTORY = "hmog_dataset"
    PROCESSED_DATA_PATH = "processed_data.pkl"
    GLOBAL_MODEL_PATH = "global_model.pkl"
    
    # Model parameters
    EMBEDDING_DIM = 128
    GLOBAL_MODEL_TYPE = 'mlp'  # 'mlp' or 'rf'
    USER_CLASSIFIER_TYPE = 'svm'  # 'svm', 'rf', or 'mlp'
    
    print("="*70)
    print("HMOG BEHAVIORAL BIOMETRICS AUTHENTICATION SYSTEM")
    print("="*70)
    print("\nThis system implements TWO approaches:")
    print("1. Traditional: One-Class SVM on raw features")
    print("2. Embedding-Based: Global feature extractor + per-user classifiers")
    print("="*70)
    
    try:
        # ========================
        # STEP 1: DATA PROCESSING
        # ========================
        print("\n" + "="*70)
        print("STEP 1: DATA PROCESSING")
        print("="*70)
        
        processor = HMOGDataProcessor(DATA_DIRECTORY)
        
        # Try to load previously processed data
        if not processor.load_processed_data(PROCESSED_DATA_PATH):
            print("\nProcessing data from scratch...")
            processor.extract_all_users()
            processor.identify_tap_events()
            
            # Extract features
            hmog_extractor = HMOGFeatureExtractor()
            processor.hmog_features = hmog_extractor.extract_hmog_features(
                processor.users_data, 
                processor.tap_events
            )
            
            keystroke_extractor = KeystrokeFeatureExtractor()
            processor.keystroke_features = keystroke_extractor.extract_keystroke_features(
                processor.users_data
            )
            
            processor.save_processed_data(PROCESSED_DATA_PATH)
        else:
            print("Loaded processed data successfully!")
        
        # ========================
        # STEP 2: FEATURE PREPARATION
        # ========================
        print("\n" + "="*70)
        print("STEP 2: FEATURE PREPARATION")
        print("="*70)
        
        feature_processor = HMOGFeatureProcessor()
        
        X, y, user_labels = feature_processor.prepare_feature_matrix(processor.hmog_features)
        print(f"\nPrepared feature matrix: {X.shape}")
        print(f"Number of users: {len(set(y))}")
        print(f"Total samples: {len(X)}")
        
        # Feature selection and transformation
        X_transformed = feature_processor.feature_selection_and_transformation(X, y)
        X_scaled = feature_processor.scale_features(X_transformed)
        
        print(f"Final feature shape: {X_scaled.shape}")
        
        # ========================
        # STEP 3: TRADITIONAL APPROACH
        # ========================
        print("\n" + "="*70)
        print("STEP 3: TRADITIONAL AUTHENTICATION (One-Class SVM)")
        print("="*70)
        
        traditional_auth = HMOGAuthenticator()
        traditional_auth.train_user_verifiers(X_scaled, y, user_labels)
        
        traditional_results = traditional_auth.evaluate_performance(X_scaled, y, user_labels)
        
        print(f"\nTraditional Approach Results:")
        print(f"  Equal Error Rate (EER): {traditional_results['eer']:.4f}")
        print(f"  Number of users evaluated: {len(traditional_results['user_scores'])}")
        print(f"  Average genuine scores: {np.mean(traditional_results['genuine_scores']):.4f}")
        print(f"  Average impostor scores: {np.mean(traditional_results['impostor_scores']):.4f}")
        
        # ========================
        # STEP 4: EMBEDDING-BASED APPROACH
        # ========================
        print("\n" + "="*70)
        print("STEP 4: EMBEDDING-BASED AUTHENTICATION")
        print("="*70)
        
        # Train or load global feature extractor
        global_extractor = GlobalFeatureExtractor(
            embedding_dim=EMBEDDING_DIM,
            model_type=GLOBAL_MODEL_TYPE
        )
        
        if os.path.exists(GLOBAL_MODEL_PATH):
            print("\nLoading pre-trained global model...")
            global_extractor.load_model(GLOBAL_MODEL_PATH)
        else:
            print("\nTraining global feature extractor...")
            # Split data for global model training (use 70% of each user's data)
            train_indices = []
            for user_id in set(y):
                user_idx = np.where(y == user_id)[0]
                n_train = int(len(user_idx) * 0.7)
                train_indices.extend(user_idx[:n_train].tolist())
            
            X_global_train = X_scaled[train_indices]
            y_global_train = y[train_indices]
            
            global_extractor.train_global_model(X_global_train, y_global_train)
            global_extractor.save_model(GLOBAL_MODEL_PATH)
        
        # Create embedding-based authenticator
        embedding_auth = EmbeddingBasedAuthenticator(global_extractor)
        
        # Train per-user classifiers
        embedding_auth.train_user_classifiers(
            X_scaled, y, user_labels, 
            classifier_type=USER_CLASSIFIER_TYPE
        )
        
        # Evaluate
        embedding_results = embedding_auth.evaluate_performance(X_scaled, y, user_labels)
        
        print(f"\nEmbedding-Based Approach Results:")
        print(f"  Overall EER: {embedding_results['overall_eer']:.4f}")
        print(f"  Number of users evaluated: {embedding_results['num_users']}")
        print(f"  Average genuine score: {embedding_results['avg_genuine_score']:.4f}")
        print(f"  Average impostor score: {embedding_results['avg_impostor_score']:.4f}")
        
        # ========================
        # STEP 5: VISUALIZATION & COMPARISON
        # ========================
        print("\n" + "="*70)
        print("STEP 5: RESULTS VISUALIZATION")
        print("="*70)
        
        visualizer = ResultVisualizer()
        
        # Print summary
        visualizer.print_summary(traditional_results, embedding_results)
        
        # Plot traditional results
        print("\nPlotting traditional approach results...")
        visualizer.plot_traditional_results(traditional_results, 
                                           save_path='traditional_results.png')
        
        # Plot embedding results
        print("Plotting embedding-based approach results...")
        visualizer.plot_embedding_results(embedding_results,
                                         save_path='embedding_results.png')
        
        # Plot comparison
        print("Plotting comparison between approaches...")
        visualizer.plot_comparison(traditional_results, embedding_results,
                                  save_path='comparison_results.png')
        
        # Plot per-user comparison
        print("Plotting per-user comparison...")
        visualizer.plot_per_user_comparison(traditional_results, embedding_results,
                                           save_path='per_user_comparison.png')
        
        print("\n" + "="*70)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*70)
        print("\nResults saved:")
        print("  - traditional_results.png")
        print("  - embedding_results.png")
        print("  - comparison_results.png")
        print("  - per_user_comparison.png")
        
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user. Exiting.")
    except Exception as e:
        print(f"\n\nError in pipeline execution: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import numpy as np  # Import here for use in main
    main()