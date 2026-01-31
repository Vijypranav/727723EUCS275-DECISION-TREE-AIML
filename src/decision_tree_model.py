import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

class DecisionTreeModel:
    """
    Wrapper for Scikit-Learn Decision Trees (Classification & Regression).
    Includes functionality for Pre-pruning and Post-pruning.
    """
    
    def __init__(self, task_type='classification', random_state=42):
        """
        Args:
            task_type (str): 'classification' or 'regression'.
            random_state (int): Seed for reproducibility.
        """
        self.task_type = task_type
        self.random_state = random_state
        self.model = None
        self.best_alpha = None
        
    def train(self, X_train, y_train, criterion='gini', max_depth=None, min_samples_split=2, min_samples_leaf=1, ccp_alpha=0.0):
        """
        Trains the Decision Tree model.
        
        Args:
            X_train: Training features.
            y_train: Training labels.
            criterion (str): 'gini' or 'entropy' for classification; 'squared_error', 'friedman_mse', 'absolute_error', 'poisson' for regression.
            max_depth (int): Pre-pruning - Maximum depth of the tree.
            min_samples_split (int): Pre-pruning - Minimum samples required to split.
            min_samples_leaf (int): Pre-pruning - Minimum samples required at a leaf node.
            ccp_alpha (float): Post-pruning - Complexity parameter for Minimal Cost-Complexity Pruning.
        """
        if self.task_type == 'classification':
            self.model = DecisionTreeClassifier(
                criterion=criterion, 
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                ccp_alpha=ccp_alpha,
                random_state=self.random_state
            )
        elif self.task_type == 'regression':
            # Regression default is usually squared_error
            # If user passes 'gini' or 'entropy' by mistake to regression, we should default or warn, but sklearn will handle invalid criterion error.
            # To be safe for regression default calls, let's logic this out.
            if criterion in ['gini', 'entropy']:
                criterion = 'squared_error' # Fallback if someone blindly passes classification criteria
            
            self.model = DecisionTreeRegressor(
                criterion=criterion,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                ccp_alpha=ccp_alpha,
                random_state=self.random_state
            )
        else:
            raise ValueError("task_type must be 'classification' or 'regression'")
            
        self.model.fit(X_train, y_train)
        
    def predict(self, X):
        if self.model is None:
            raise Exception("Model not trained yet.")
        return self.model.predict(X)
        
    def evaluate(self, X_test, y_test):
        """
        Evaluates the model and returns a dictionary of metrics.
        """
        predictions = self.predict(X_test)
        
        if self.task_type == 'classification':
            acc = accuracy_score(y_test, predictions)
            return {'accuracy': acc}
        else:
            mse = mean_squared_error(y_test, predictions)
            r2 = r2_score(y_test, predictions)
            return {'mse': mse, 'r2': r2}

    def get_feature_importance(self, feature_names):
        """
        Returns a sorted list of feature importances.
        """
        if self.model is None:
            raise Exception("Model not trained yet.")
            
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        result = []
        for f in range(len(feature_names)):
            result.append((feature_names[indices[f]], importances[indices[f]]))
            
        return result
        
    def cost_complexity_pruning_path(self, X_train, y_train):
        """
        Computes the pruning path for Post-Pruning analysis.
        
        Returns:
            ccp_alphas: Effective alphas of subtree during pruning.
            impurities: Total impurity of leaves for the tree at each step.
        """
        path = self.model.cost_complexity_pruning_path(X_train, y_train)
        return path.ccp_alphas, path.impurities
