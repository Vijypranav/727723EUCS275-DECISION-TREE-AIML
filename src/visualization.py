import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import os

class Visualizer:
    """
    Helper class to generate and save visualizations.
    """
    
    def __init__(self, output_dir='outputs'):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def plot_tree_structure(self, model, feature_names, class_names=None, filename='tree_structure.png'):
        """
        Plots the decision tree (limited depth for readability if needed).
        """
        plt.figure(figsize=(20, 10))
        plot_tree(
            model.model, # Access scikit-learn model inside wrapper
            feature_names=feature_names,
            class_names=class_names,
            filled=True,
            rounded=True,
            fontsize=10
        )
        plt.title(f"Decision Tree Visualization ({model.task_type})")
        plt.savefig(os.path.join(self.output_dir, filename), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved tree visualization to {filename}")

    def plot_feature_importance(self, feature_importances, filename='feature_importance.png'):
        """
        Plots bar chart of feature importances.
        """
        names, values = zip(*feature_importances)
        
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(names)), values, align='center')
        plt.yticks(range(len(names)), names)
        plt.xlabel("Importance")
        plt.title("Feature Importance")
        plt.gca().invert_yaxis() # Highest importance on top
        plt.savefig(os.path.join(self.output_dir, filename), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved feature importance to {filename}")

    def plot_pruning_path(self, ccp_alphas, impurities, filename='pruning_path.png'):
        """
        Plots impurity vs effective alpha for training set.
        """
        plt.figure(figsize=(10, 6))
        plt.plot(ccp_alphas[:-1], impurities[:-1], marker='o', drawstyle="steps-post")
        plt.xlabel("effective alpha")
        plt.ylabel("total impurity of leaves")
        plt.title("Total Impurity vs effective alpha for training set")
        plt.savefig(os.path.join(self.output_dir, filename))
        plt.close()
        print(f"Saved pruning path to {filename}")
        
    def plot_accuracy_vs_alpha(self, ccp_alphas, train_scores, test_scores, metric_name='Accuracy', filename='accuracy_vs_alpha.png'):
        """
        Plots Train vs Test score for different alpha values.
        """
        plt.figure(figsize=(10, 6))
        plt.plot(ccp_alphas, train_scores, marker='o', label="Train", drawstyle="steps-post")
        plt.plot(ccp_alphas, test_scores, marker='o', label="Test", drawstyle="steps-post")
        plt.xlabel("alpha")
        plt.ylabel(metric_name)
        plt.title(f"{metric_name} vs alpha")
        plt.legend()
        plt.savefig(os.path.join(self.output_dir, filename))
        plt.close()
        print(f"Saved accuracy/metric vs alpha plot to {filename}")
