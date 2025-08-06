"""
Predictive Maintenance with Survival Analysis
- Uses Cox Proportional Hazards + XGBoost for RUL estimation
- Processes equipment sensor data with failure events
- Outputs survival curves and RUL predictions
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
PLOT_DPI = 120
TIME_WINDOW = 6  # Number of historical readings to consider

# Sample data (would normally load from file)
data = [
['E001','2023-01-01 08:00:00',72.5,4.2,120.3,5.6,150,0,1],
['E001','2023-01-01 08:30:00',73.1,4.3,120.1,5.7,180,0,1],
['E001','2023-01-01 09:00:00',74.2,4.5,119.8,5.8,210,0,1],
['E001','2023-01-01 09:30:00',75.8,4.7,119.5,5.9,240,0,1],
['E001','2023-01-01 10:00:00',77.3,5.0,119.0,6.1,270,0,1],
['E001','2023-01-01 10:30:00',79.1,5.3,118.5,6.3,300,0,1],
['E001','2023-01-01 11:00:00',81.2,5.7,117.8,6.5,330,0,1],
['E001','2023-01-01 11:30:00',83.5,6.2,117.0,6.8,360,0,1],
['E001','2023-01-01 12:00:00',86.1,6.8,116.0,7.1,390,0,1],
['E001','2023-01-01 12:30:00',89.0,7.5,114.8,7.5,420,1,0],
['E002','2023-01-01 08:00:00',71.8,3.9,121.0,5.4,120,0,1],
['E002','2023-01-01 08:30:00',72.3,4.0,120.8,5.5,150,0,1],
['E002','2023-01-01 09:00:00',73.0,4.1,120.5,5.6,180,0,1],
['E002','2023-01-01 09:30:00',74.1,4.3,120.2,5.7,210,0,1],
['E002','2023-01-01 10:00:00',75.5,4.6,119.8,5.9,240,0,1],
['E002','2023-01-01 10:30:00',77.2,5.0,119.3,6.1,270,0,1],
['E002','2023-01-01 11:00:00',79.3,5.4,118.7,6.3,300,0,1],
['E002','2023-01-01 11:30:00',81.7,5.9,117.9,6.6,330,0,1],
['E002','2023-01-01 12:00:00',84.5,6.5,117.0,7.0,360,0,1],
['E002','2023-01-01 12:30:00',87.6,7.2,115.8,7.4,390,1,0],
['E003','2023-01-01 08:00:00',70.2,3.5,122.5,5.1,90,0,1],
['E003','2023-01-01 08:30:00',70.8,3.6,122.3,5.2,120,0,1],
['E003','2023-01-01 09:00:00',71.6,3.7,122.0,5.3,150,0,1],
['E003','2023-01-01 09:30:00',72.7,3.9,121.7,5.4,180,0,1],
['E003','2023-01-01 10:00:00',74.1,4.2,121.3,5.6,210,0,1],
['E003','2023-01-01 10:30:00',75.9,4.5,120.8,5.8,240,0,1],
['E003','2023-01-01 11:00:00',78.1,4.9,120.2,6.1,270,0,1],
['E003','2023-01-01 11:30:00',80.7,5.4,119.5,6.4,300,0,1],
['E003','2023-01-01 12:00:00',83.7,6.0,118.6,6.8,330,0,1],
['E003','2023-01-01 12:30:00',87.1,6.7,117.5,7.2,360,1,0],
['E004','2023-01-01 08:00:00',73.2,4.5,119.8,5.8,180,0,1],
['E004','2023-01-01 08:30:00',73.9,4.6,119.6,5.9,210,0,1],
['E004','2023-01-01 09:00:00',74.9,4.8,119.3,6.0,240,0,1],
['E004','2023-01-01 09:30:00',76.3,5.1,118.9,6.2,270,0,1],
['E004','2023-01-01 10:00:00',78.0,5.4,118.4,6.4,300,0,1],
['E004','2023-01-01 10:30:00',80.1,5.8,117.8,6.7,330,0,1],
['E004','2023-01-01 11:00:00',82.6,6.3,117.0,7.0,360,0,1],
['E004','2023-01-01 11:30:00',85.5,6.9,116.1,7.4,390,0,1],
['E004','2023-01-01 12:00:00',88.8,7.6,115.0,7.8,420,1,0],
['E005','2023-01-01 08:00:00',71.0,3.8,121.8,5.3,120,0,1],
['E005','2023-01-01 08:30:00',71.6,3.9,121.6,5.4,150,0,1],
['E005','2023-01-01 09:00:00',72.4,4.0,121.3,5.5,180,0,1],
['E005','2023-01-01 09:30:00',73.5,4.2,121.0,5.6,210,0,1],
['E005','2023-01-01 10:00:00',74.9,4.5,120.6,5.8,240,0,1],
['E005','2023-01-01 10:30:00',76.7,4.8,120.1,6.0,270,0,1],
['E005','2023-01-01 11:00:00',78.9,5.2,119.5,6.3,300,0,1],
['E005','2023-01-01 11:30:00',81.5,5.7,118.7,6.6,330,0,1],
['E005','2023-01-01 12:00:00',84.5,6.3,117.8,7.0,360,0,1],
['E005','2023-01-01 12:30:00',87.9,7.0,116.7,7.4,390,1,0],
['E006','2023-01-01 08:00:00',72.8,4.3,120.5,5.7,150,0,1],
['E006','2023-01-01 08:30:00',73.4,4.4,120.3,5.8,180,0,1],
['E006','2023-01-01 09:00:00',74.3,4.6,120.0,5.9,210,0,1],
['E006','2023-01-01 09:30:00',75.6,4.8,119.7,6.1,240,0,1],
['E006','2023-01-01 10:00:00',77.2,5.1,119.2,6.3,270,0,1],
['E006','2023-01-01 10:30:00',79.2,5.5,118.6,6.5,300,0,1],
['E006','2023-01-01 11:00:00',81.6,6.0,117.9,6.8,330,0,1],
['E006','2023-01-01 11:30:00',84.4,6.6,117.0,7.2,360,0,1],
['E006','2023-01-01 12:00:00',87.6,7.3,115.9,7.6,390,1,0],
['E007','2023-01-01 08:00:00',70.5,3.6,122.2,5.2,90,0,1],
['E007','2023-01-01 08:30:00',71.1,3.7,122.0,5.3,120,0,1],
['E007','2023-01-01 09:00:00',71.9,3.8,121.7,5.4,150,0,1],
['E007','2023-01-01 09:30:00',73.0,4.0,121.4,5.5,180,0,1],
['E007','2023-01-01 10:00:00',74.4,4.3,121.0,5.7,210,0,1],
['E007','2023-01-01 10:30:00',76.2,4.6,120.5,5.9,240,0,1],
['E007','2023-01-01 11:00:00',78.4,5.0,119.9,6.2,270,0,1],
['E007','2023-01-01 11:30:00',81.0,5.5,119.1,6.5,300,0,1],
['E007','2023-01-01 12:00:00',84.0,6.1,118.2,6.9,330,0,1],
['E007','2023-01-01 12:30:00',87.4,6.8,117.1,7.3,360,1,0]
]

def prepare_data(raw_data):
    """Convert raw data to structured DataFrame with feature engineering"""
    df = pd.DataFrame(raw_data, columns=[
        'equipment_id', 'timestamp', 'temperature_C', 'vibration_mm_s', 
        'pressure_psi', 'power_consumption_kW', 'operating_hours',
        'failure_event', 'censored'
    ])
    
    # Convert types
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['failure_event'] = df['failure_event'].astype(bool)
    df['censored'] = df['censored'].astype(bool)
    
    # Feature engineering
    df['temp_change_rate'] = df.groupby('equipment_id')['temperature_C'].diff() / 0.5  # 30min intervals
    df['vib_change_rate'] = df.groupby('equipment_id')['vibration_mm_s'].diff() / 0.5
    df['pressure_change_rate'] = df.groupby('equipment_id')['pressure_psi'].diff() / 0.5
    
    # Rolling statistics
    for window in [3, 6]:  # 90min and 3hr windows
        df[f'temp_rolling_avg_{window}'] = df.groupby('equipment_id')['temperature_C'].rolling(window).mean().values
        df[f'vib_rolling_max_{window}'] = df.groupby('equipment_id')['vibration_mm_s'].rolling(window).max().values
    
    # Time to failure calculation
    failure_times = df[df['failure_event']].groupby('equipment_id')['operating_hours'].first()
    df = df.merge(failure_times, on='equipment_id', how='left', suffixes=('', '_at_failure'))
    df['time_to_failure'] = df['operating_hours_at_failure'] - df['operating_hours']
    
    # Remove records after failure
    df = df[df['time_to_failure'] >= 0]
    
    return df.dropna()

def survival_analysis(df):
    """Perform Cox Proportional Hazards survival analysis"""
    print("\n=== Survival Analysis ===")
    
    # Prepare data for lifelines
    features = [
        'temperature_C', 'vibration_mm_s', 'pressure_psi',
        'power_consumption_kW', 'temp_change_rate', 'vib_change_rate',
        'pressure_change_rate', 'temp_rolling_avg_3', 'temp_rolling_avg_6',
        'vib_rolling_max_3', 'vib_rolling_max_6'
    ]
    
    survival_df = df[features + ['time_to_failure', 'failure_event']].copy()
    survival_df.rename(columns={'failure_event': 'event'}, inplace=True)
    
    # Split data
    train, test = train_test_split(
        survival_df, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    # Fit Cox model
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(train, duration_col='time_to_failure', event_col='event')
    
    # Evaluate
    print("\nCox Model Summary:")
    cph.print_summary()
    
    concordance = concordance_index(
        test['time_to_failure'],
        -cph.predict_partial_hazard(test),
        test['event']
    )
    print(f"\nConcordance Index: {concordance:.3f}")
    
    # Plot important features
    cph.plot_partial_hazards()
    plt.title("Partial Hazards Plot")
    plt.tight_layout()
    plt.show()
    
    return cph

def xgboost_classification(df):
    """Predict failure probability using XGBoost"""
    print("\n=== XGBoost Classification ===")
    
    # Create classification labels (1 if failure within next 3 hours)
    df['failure_soon'] = (df['time_to_failure'] <= 3).astype(int)
    
    features = [
        'temperature_C', 'vibration_mm_s', 'pressure_psi',
        'power_consumption_kW', 'temp_change_rate', 'vib_change_rate',
        'pressure_change_rate', 'temp_rolling_avg_3', 'temp_rolling_avg_6',
        'vib_rolling_max_3', 'vib_rolling_max_6', 'operating_hours'
    ]
    
    X = df[features]
    y = df['failure_soon']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    # Build pipeline
    numeric_features = features
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features)
        ])
    
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            scale_pos_weight=10  # Account for class imbalance
        ))
    ])
    
    # Train
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print(f"\nROC AUC Score: {roc_auc_score(y_test, y_proba):.3f}")
    
    # Feature importance
    feature_importance = model.named_steps['classifier'].feature_importances_
    sorted_idx = np.argsort(feature_importance)
    
    plt.figure(figsize=(10, 6), dpi=PLOT_DPI)
    plt.barh(np.array(features)[sorted_idx], feature_importance[sorted_idx])
    plt.title("XGBoost Feature Importance")
    plt.tight_layout()
    plt.show()
    
    return model

def predict_rul(equipment_id, df, cph_model, xgb_model):
    """Predict remaining useful life for specific equipment"""
    equipment_data = df[df['equipment_id'] == equipment_id].sort_values('timestamp')
    
    if len(equipment_data) == 0:
        print(f"No data found for equipment {equipment_id}")
        return
    
    # Get latest reading
    latest = equipment_data.iloc[-1]
    
    # Survival curve
    plt.figure(figsize=(10, 6), dpi=PLOT_DPI)
    cph_model.predict_survival_function(latest.to_frame().T).plot()
    plt.title(f"Survival Probability Curve for {equipment_id}")
    plt.xlabel("Operating Hours")
    plt.ylabel("Survival Probability")
    plt.grid(True)
    plt.show()
    
    # XGBoost prediction
    features = [
        'temperature_C', 'vibration_mm_s', 'pressure_psi',
        'power_consumption_kW', 'temp_change_rate', 'vib_change_rate',
        'pressure_change_rate', 'temp_rolling_avg_3', 'temp_rolling_avg_6',
        'vib_rolling_max_3', 'vib_rolling_max_6', 'operating_hours'
    ]
    
    proba = xgb_model.predict_proba(latest[features].to_frame().T)[0, 1]
    print(f"\nFailure probability within next 3 hours: {proba:.1%}")
    
    # Median remaining life from Cox model
    median_remaining = cph_model.predict_median(latest.to_frame().T)
    print(f"Predicted median remaining useful life: {median_remaining[0]:.1f} hours")

def main():
    # Load and prepare data
    print("Loading and preparing data...")
    df = prepare_data(data)
    
    # Survival analysis
    cph_model = survival_analysis(df)
    
    # XGBoost classification
    xgb_model = xgboost_classification(df)
    
    # Example prediction
    example_equipment = 'E003'
    print(f"\nMaking predictions for equipment {example_equipment}...")
    predict_rul(example_equipment, df, cph_model, xgb_model)

if __name__ == "__main__":
    main()
