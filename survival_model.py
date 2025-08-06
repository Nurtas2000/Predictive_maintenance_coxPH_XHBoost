import pandas as pd
from lifelines import CoxPHFitter
from sklearn.base import BaseEstimator
import joblib

class SurvivalModel(BaseEstimator):
    def __init__(self, duration_col='operating_hours', 
                 event_col='failure_event', **kwargs):
        self.duration_col = duration_col
        self.event_col = event_col
        self.model = CoxPHFitter(**kwargs)
        
    def fit(self, X, y=None):
        """Fit Cox Proportional Hazards model"""
        df = X.copy()
        df[self.event_col] = y
        self.model.fit(df, 
                      duration_col=self.duration_col,
                      event_col=self.event_col)
        return self
        
    def predict_hazard(self, X):
        """Predict hazard ratios"""
        return self.model.predict_partial_hazard(X)
    
    def predict_survival(self, X, times):
        """Predict survival probabilities"""
        return self.model.predict_survival_function(X, times=times)
    
    def save(self, path):
        """Save model to file"""
        joblib.dump(self, path)
        
    @classmethod
    def load(cls, path):
        """Load model from file"""
        return joblib.load(path)
