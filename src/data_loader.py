import pandas as pd
from sklearn.datasets import load_iris, load_wine, fetch_california_housing
from sklearn.model_selection import train_test_split

class DataLoader:
    """
    Handles loading of datasets for classification and regression tasks.
    """

    @staticmethod
    def load_classification_data(dataset_name='iris', test_size=0.2, random_state=42):
        """
        Loads a classification dataset.
        
        Args:
            dataset_name (str): 'iris' or 'wine'.
            test_size (float): Proportion of dataset to include in the test split.
            random_state (int): Random state for reproducibility.
            
        Returns:
            X_train, X_test, y_train, y_test, feature_names, class_names
        """
        if dataset_name.lower() == 'iris':
            data = load_iris()
        elif dataset_name.lower() == 'wine':
            data = load_wine()
        else:
            raise ValueError(f"Dataset {dataset_name} not supported. Choost 'iris' or 'wine'.")
            
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target, name='target')
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        return X_train, X_test, y_train, y_test, data.feature_names, data.target_names

    @staticmethod
    def load_regression_data(dataset_name='california', test_size=0.2, random_state=42):
        """
        Loads a regression dataset.
        
        Args:
            dataset_name (str): 'california'.
            test_size (float): Proportion of dataset to include in the test split.
            random_state (int): Random state for reproducibility.
            
        Returns:
            X_train, X_test, y_train, y_test, feature_names
        """
        if dataset_name.lower() == 'california':
            data = fetch_california_housing()
        else:
            raise ValueError(f"Dataset {dataset_name} not supported. Choose 'california'.")
            
        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target, name='target')
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        return X_train, X_test, y_train, y_test, data.feature_names
