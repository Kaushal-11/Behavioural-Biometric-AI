import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List


class ResultVisualizer:
    """Visualize authentication results and comparisons"""
    
    def __init__(self):
        self.colors = {
            'genuine': 'green',
            'impostor': 'red',
            'baseline': 'blue',
            'embedding': 'orange'
        }
    
    def plot_traditional_results(self, results: Dict, save_path: str = None):
        """Plot traditional authentication results"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Score distribution
        axes[0].hist(results['genuine_scores'], bins=30, alpha=0.7, 
                    label='Genuine', color=self.colors['genuine'])
        axes[0].hist(results['impostor_scores'], bins=30, alpha=0.7, 
                    label='Impostor', color=self.colors['impostor'])
        axes[0].set_xlabel('Authentication Scores')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Traditional Approach: Score Distribution')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Per-user EER
        user_eers = []
        for user_data in results['user_scores'].values():
            if len(user_data['genuine']) > 0 and len(user_data['impostor']) > 0:
                y_true = [1] * len(user_data['genuine']) + [0] * len(user_data['impostor'])
                y_scores = user_data['genuine'] + user_data['impostor']
                from sklearn.metrics import roc_curve
                fpr, tpr, _ = roc_curve(y_true, y_scores)
                fnr = 1 - tpr
                eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
                user_eers.append(eer)
        
        axes[1].hist(user_eers, bins=20, alpha=0.7, color=self.colors['baseline'])
        axes[1].set_xlabel('Equal Error Rate')
        axes[1].set_ylabel('Number of Users')
        axes[1].set_title('Traditional Approach: Per-User EER Distribution')
        axes[1].axvline(results['eer'], color='red', linestyle='--', 
                       label=f'Overall EER: {results["eer"]:.4f}')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_embedding_results(self, results: Dict, save_path: str = None):
        """Plot embedding-based authentication results"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Score distribution
        axes[0].hist(results['genuine_scores'], bins=30, alpha=0.7, 
                    label='Genuine', color=self.colors['genuine'])
        axes[0].hist(results['impostor_scores'], bins=30, alpha=0.7, 
                    label='Impostor', color=self.colors['impostor'])
        axes[0].set_xlabel('Confidence Scores')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Embedding-Based Approach: Score Distribution')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Per-user EER
        user_eers = list(results['per_user_eer'].values())
        
        axes[1].hist(user_eers, bins=20, alpha=0.7, color=self.colors['embedding'])
        axes[1].set_xlabel('Equal Error Rate')
        axes[1].set_ylabel('Number of Users')
        axes[1].set_title('Embedding-Based Approach: Per-User EER Distribution')
        axes[1].axvline(results['overall_eer'], color='red', linestyle='--', 
                       label=f'Overall EER: {results["overall_eer"]:.4f}')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_comparison(self, traditional_results: Dict, embedding_results: Dict, 
                       save_path: str = None):
        """Compare traditional and embedding-based approaches"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Score distributions comparison
        axes[0, 0].hist(traditional_results['genuine_scores'], bins=30, alpha=0.5, 
                       label='Traditional - Genuine', color='lightgreen')
        axes[0, 0].hist(embedding_results['genuine_scores'], bins=30, alpha=0.5, 
                       label='Embedding - Genuine', color='darkgreen')
        axes[0, 0].set_xlabel('Scores')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Genuine Score Distribution Comparison')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        axes[0, 1].hist(traditional_results['impostor_scores'], bins=30, alpha=0.5, 
                       label='Traditional - Impostor', color='lightcoral')
        axes[0, 1].hist(embedding_results['impostor_scores'], bins=30, alpha=0.5, 
                       label='Embedding - Impostor', color='darkred')
        axes[0, 1].set_xlabel('Scores')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Impostor Score Distribution Comparison')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        # EER comparison
        methods = ['Traditional', 'Embedding-Based']
        eers = [traditional_results['eer'], embedding_results['overall_eer']]
        colors = [self.colors['baseline'], self.colors['embedding']]
        
        bars = axes[1, 0].bar(methods, eers, color=colors, alpha=0.7)
        axes[1, 0].set_ylabel('Equal Error Rate (EER)')
        axes[1, 0].set_title('Overall EER Comparison')
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, eer in zip(bars, eers):
            height = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                          f'{eer:.4f}', ha='center', va='bottom')
        
        # Improvement percentage
        improvement = ((traditional_results['eer'] - embedding_results['overall_eer']) / 
                      traditional_results['eer']) * 100
        
        axes[1, 1].text(0.5, 0.6, f'EER Improvement', 
                       ha='center', fontsize=16, weight='bold')
        axes[1, 1].text(0.5, 0.4, f'{improvement:.2f}%', 
                       ha='center', fontsize=36, 
                       color='green' if improvement > 0 else 'red')
        axes[1, 1].text(0.5, 0.2, 
                       f'Traditional: {traditional_results["eer"]:.4f}\n'
                       f'Embedding: {embedding_results["overall_eer"]:.4f}',
                       ha='center', fontsize=12)
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_per_user_comparison(self, traditional_results: Dict, 
                                 embedding_results: Dict, save_path: str = None):
        """Plot per-user EER comparison"""
        # Extract per-user EERs
        trad_user_eers = {}
        for user_id, user_data in traditional_results['user_scores'].items():
            if len(user_data['genuine']) > 0 and len(user_data['impostor']) > 0:
                y_true = [1] * len(user_data['genuine']) + [0] * len(user_data['impostor'])
                y_scores = user_data['genuine'] + user_data['impostor']
                from sklearn.metrics import roc_curve
                fpr, tpr, _ = roc_curve(y_true, y_scores)
                fnr = 1 - tpr
                eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
                trad_user_eers[user_id] = eer
        
        emb_user_eers = embedding_results['per_user_eer']
        
        # Find common users
        common_users = set(trad_user_eers.keys()) & set(emb_user_eers.keys())
        
        if len(common_users) == 0:
            print("No common users found for comparison")
            return
        
        # Plot comparison
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(common_users))
        width = 0.35
        
        trad_eers = [trad_user_eers[user] for user in common_users]
        emb_eers = [emb_user_eers[user] for user in common_users]
        
        ax.bar(x - width/2, trad_eers, width, label='Traditional', 
               color=self.colors['baseline'], alpha=0.7)
        ax.bar(x + width/2, emb_eers, width, label='Embedding-Based', 
               color=self.colors['embedding'], alpha=0.7)
        
        ax.set_xlabel('Users')
        ax.set_ylabel('Equal Error Rate (EER)')
        ax.set_title('Per-User EER Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels([f'U{i+1}' for i in range(len(common_users))], rotation=45)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_summary(self, traditional_results: Dict, embedding_results: Dict):
        """Print summary statistics"""
        print("\n" + "="*70)
        print("AUTHENTICATION PERFORMANCE SUMMARY")
        print("="*70)
        
        print("\nTRADITIONAL APPROACH (One-Class SVM):")
        print(f"  Overall EER: {traditional_results['eer']:.4f}")
        print(f"  Average Genuine Score: {np.mean(traditional_results['genuine_scores']):.4f}")
        print(f"  Average Impostor Score: {np.mean(traditional_results['impostor_scores']):.4f}")
        print(f"  Number of Users: {len(traditional_results['user_scores'])}")
        
        print("\nEMBEDDING-BASED APPROACH (Global Extractor + Classifiers):")
        print(f"  Overall EER: {embedding_results['overall_eer']:.4f}")
        print(f"  Average Genuine Score: {embedding_results['avg_genuine_score']:.4f}")
        print(f"  Average Impostor Score: {embedding_results['avg_impostor_score']:.4f}")
        print(f"  Number of Users: {embedding_results['num_users']}")
        
        print("\nCOMPARISON:")
        improvement = ((traditional_results['eer'] - embedding_results['overall_eer']) / 
                      traditional_results['eer']) * 100
        print(f"  EER Improvement: {improvement:.2f}%")
        print(f"  Better Approach: {'Embedding-Based' if improvement > 0 else 'Traditional'}")
        
        print("="*70 + "\n")