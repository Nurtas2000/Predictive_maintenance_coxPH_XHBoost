import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class DataProcessor:
    def __init__(self, config):
        self.config = config
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load and preprocess raw data"""
        df = pd.read_csv(self.config['data_path'], parse_dates=['timestamp'])
        
        # Create time-to-failure target
        df['rul'] = df.groupby('equipment_id')['operating_hours'].transform('max') - df['operating_hours']
        df['failed'] = df.groupby('equipment_id')['failure_event'].transform('max')
        
        return df
    
    def prepare_survival_data(self, df):
        """Prepare data for survival analysis"""
        features = df[self.config['survival_features']]
        duration = df[self.config['duration_col']]
        event = df[self.config['event_col']]
        
        return features, duration, event
    
    def prepare_rul_data(self, df):
        """Prepare data for RUL estimation"""
        features = df[self.config['rul_features']]
        target = df['rul']
        
        # Normalize features
        features_scaled = self.scaler.fit_transform(features)
        
        return features_scaled, target
    
    def train_test_split(self, X, y, test_size=0.2):
        """Custom train-test split that maintains equipment groups"""
        equipment_ids = X.index.get_level_values('equipment_id').unique()
        train_ids, test_ids = train_test_split(equipment_ids, test_size=test_size)
        
        X_train = X.loc[train_ids]
        X_test = X.loc[test_ids]
        y_train = y.loc[train_ids]
        y_test = y.loc[test_ids]
        
        return X_train, X_test, y_train, y_test
