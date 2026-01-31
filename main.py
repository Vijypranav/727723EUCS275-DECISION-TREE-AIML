import sys
import os
import matplotlib.pyplot as plt
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DataLoader
from decision_tree_model import DecisionTreeModel
from visualization import Visualizer

def run_classification_analysis():
    print("="*50)
    print("Starting Classification Analysis (Iris Dataset)")
    print("="*50)
    
    # 1. Load Data
    X_train, X_test, y_train, y_test, feature_names, class_names = DataLoader.load_classification_data('iris')
    print(f"Data loaded. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    
    # 2. Train Initial Model (Unpruned) - Using Gini Index
    dt = DecisionTreeModel(task_type='classification')
    dt.train(X_train, y_train, criterion='gini', max_depth=None) # Fully grown
    metrics = dt.evaluate(X_test, y_test)
    print(f"Initial Unpruned Tree (Gini) - Test Accuracy: {metrics['accuracy']:.4f}")
    
    # Brief comparison with Entropy
    dt_entropy = DecisionTreeModel(task_type='classification')
    dt_entropy.train(X_train, y_train, criterion='entropy', max_depth=None)
    metrics_ent = dt_entropy.evaluate(X_test, y_test)
    print(f"Initial Unpruned Tree (Entropy) - Test Accuracy: {metrics_ent['accuracy']:.4f}")
    
    viz = Visualizer(output_dir='outputs/classification')
    viz.plot_tree_structure(dt, feature_names, class_names, filename='tree_initial.png')
    
    # 3. Post-Pruning Analysis (Cost Complexity Pruning)
    print("\nPerforming Post-Pruning Analysis...")
    ccp_alphas, impurities = dt.cost_complexity_pruning_path(X_train, y_train)
    viz.plot_pruning_path(ccp_alphas, impurities, filename='pruning_path.png')
    
    # Train models with different alphas
    clfs = []
    for ccp_alpha in ccp_alphas:
        clf = DecisionTreeModel(task_type='classification')
        clf.train(X_train, y_train, ccp_alpha=ccp_alpha)
        clfs.append(clf)
        
    # Remove the last element in clfs and ccp_alphas, because it is the trivial tree with only one node.
    clfs = clfs[:-1]
    ccp_alphas = ccp_alphas[:-1]
    
    train_scores = [clf.evaluate(X_train, y_train)['accuracy'] for clf in clfs]
    test_scores = [clf.evaluate(X_test, y_test)['accuracy'] for clf in clfs]
    
    viz.plot_accuracy_vs_alpha(ccp_alphas, train_scores, test_scores, metric_name="Accuracy")
    
    # Find best alpha
    best_idx = np.argmax(test_scores)
    best_alpha = ccp_alphas[best_idx]
    print(f"Best ccp_alpha found: {best_alpha:.4f} with Test Accuracy: {test_scores[best_idx]:.4f}")
    
    # 4. Final Optimized Model
    print("\nTraining Final Optimized Model...")
    final_dt = DecisionTreeModel(task_type='classification')
    final_dt.train(X_train, y_train, ccp_alpha=best_alpha)
    
    viz.plot_tree_structure(final_dt, feature_names, class_names, filename='tree_optimized.png')
    
    # Feature Importance
    importances = final_dt.get_feature_importance(feature_names)
    viz.plot_feature_importance(importances, filename='feature_importance.png')
    
    print("\nClassification Analysis Complete.")

def run_regression_analysis():
    print("\n" + "="*50)
    print("Starting Regression Analysis (California Housing)")
    print("="*50)
    
    # 1. Load Data
    X_train, X_test, y_train, y_test, feature_names = DataLoader.load_regression_data('california')
    print(f"Data loaded. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    
    # 2. Train Initial Model
    # Regressors can be very huge, let's limit depth slightly for initial viz or just pre-prune
    dt = DecisionTreeModel(task_type='regression')
    # Pre-pruning example: limit depth to avoid massive overfitting instantly
    dt.train(X_train, y_train, max_depth=5) 
    metrics = dt.evaluate(X_test, y_test)
    print(f"Initial Tree (max_depth=5) - MSE: {metrics['mse']:.4f}, R2: {metrics['r2']:.4f}")
    
    viz = Visualizer(output_dir='outputs/regression')
    viz.plot_tree_structure(dt, feature_names, filename='tree_initial.png')
    
    # 3. Post-Pruning Analysis
    # Note: CCP path calculation on large regression datasets can be slow or produce huge number of alphas.
    # We will try a reduced set or just demonstrate pre-pruning optimization.
    # Let's do Pre-pruning optimization (Max Depth tuning) as an alternative demonstration to Post-pruning.
    
    print("\nPerforming Pre-Pruning Analysis (Max Depth Tuning)...")
    depths = range(2, 12)
    train_scores = []
    test_scores = []
    
    for d in depths:
        reg = DecisionTreeModel(task_type='regression')
        reg.train(X_train, y_train, max_depth=d)
        train_scores.append(reg.evaluate(X_train, y_train)['r2'])
        test_scores.append(reg.evaluate(X_test, y_test)['r2'])
        
    viz.plot_accuracy_vs_alpha(depths, train_scores, test_scores, metric_name="R2 Score", filename='r2_vs_depth.png')
    
    best_idx = np.argmax(test_scores)
    best_depth = depths[best_idx]
    print(f"Best max_depth found: {best_depth} with Test R2: {test_scores[best_idx]:.4f}")
    
    # 4. Final Optimized Model
    final_reg = DecisionTreeModel(task_type='regression')
    final_reg.train(X_train, y_train, max_depth=best_depth)
    
    viz.plot_tree_structure(final_reg, feature_names, filename='tree_optimized.png')
    
    importances = final_reg.get_feature_importance(feature_names)
    viz.plot_feature_importance(importances, filename='feature_importance.png')
    
    print("\nRegression Analysis Complete.")

if __name__ == "__main__":
    run_classification_analysis()
    run_regression_analysis()
