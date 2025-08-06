from xgboost import XGBRegressor
from sklearn.base import BaseEstimator
import joblib

class RULEstimator(BaseEstimator):
    def __init__(self, n_estimators=100, max_depth=5, **kwargs):
        self.model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            **kwargs
        )
        
    def fit(self, X, y):
        """Train RUL estimator"""
        self.model.fit(X, y)
        return self
        
    def predict(self, X):
        """Predict remaining useful life"""
        return self.model.predict(X)
    
    def save(self, path):
        """Save model to file"""
        joblib.dump(self, path)
        
    @classmethod
    def load(cls, path):
        """Load model from file"""
        return joblib.load(path)
