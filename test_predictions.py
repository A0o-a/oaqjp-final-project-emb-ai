#!/usr/bin/env python3
"""
Test script to verify the trained model can make predictions
"""

import joblib
import pandas as pd
import numpy as np

def test_model_predictions():
    """Test the trained model with sample predictions"""
    
    print("=" * 60)
    print("TESTING RENEWABLE ENERGY CLASSIFIER")
    print("=" * 60)
    
    try:
        # Load the trained model and preprocessing objects
        print("\n1. Loading trained model and preprocessors...")
        model = joblib.load('Models/rf_type_classifier_tuned.joblib')
        le_region = joblib.load('Models/region_encoder.joblib')
        scaler = joblib.load('Models/scaler.joblib')
        print("✓ Model and preprocessors loaded successfully")
        
        # Get available regions
        print(f"\n2. Available regions: {list(le_region.classes_)}")
        
        # Test cases
        test_cases = [
            {'Region': 'Riyadh', 'Capacity_GW': 2.5, 'Tendering_Year': 2020},
            {'Region': 'Makkah', 'Capacity_GW': 1.2, 'Tendering_Year': 2019},
            {'Region': 'Eastern', 'Capacity_GW': 3.8, 'Tendering_Year': 2021},
            {'Region': 'Aseer', 'Capacity_GW': 0.8, 'Tendering_Year': 2022},
            {'Region': 'Hail', 'Capacity_GW': 4.5, 'Tendering_Year': 2023},
        ]
        
        print(f"\n3. Testing {len(test_cases)} sample projects...")
        print("-" * 60)
        
        for i, test_case in enumerate(test_cases, 1):
            # Prepare input data
            input_data = pd.DataFrame([test_case])
            
            # Preprocess
            input_data['Region_encoded'] = le_region.transform(input_data['Region'])
            input_data = input_data.drop('Region', axis=1)
            numerical_features = ['Capacity_GW', 'Tendering_Year']
            input_data[numerical_features] = scaler.transform(input_data[numerical_features])
            
            # Make prediction
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0]
            
            # Display results
            print(f"\nTest Case {i}:")
            print(f"  Region: {test_case['Region']}")
            print(f"  Capacity: {test_case['Capacity_GW']} GW")
            print(f"  Tendering Year: {test_case['Tendering_Year']}")
            print(f"  → Prediction: {prediction}")
            print(f"  → Confidence: Solar={probability[0]:.2%}, Wind={probability[1]:.2%}")
        
        print("\n" + "=" * 60)
        print("✓ All predictions completed successfully!")
        print("=" * 60)
        
        # Model info
        print("\n4. Model Information:")
        print(f"  - Model Type: {type(model).__name__}")
        print(f"  - Number of Trees: {model.n_estimators}")
        print(f"  - Max Depth: {model.max_depth}")
        print(f"  - Number of Features: {model.n_features_in_}")
        
        # Feature importance
        print("\n5. Feature Importance:")
        feature_names = ['Capacity_GW', 'Tendering_Year', 'Region_encoded']
        for name, importance in zip(feature_names, model.feature_importances_):
            print(f"  - {name}: {importance:.4f}")
        
        return True
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: Model files not found")
        print(f"   Please run 'renewable_energy_classifier.py' first to train the model")
        return False
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_data_loading():
    """Test that the data file can be loaded"""
    print("\n" + "=" * 60)
    print("TESTING DATA LOADING")
    print("=" * 60)
    
    try:
        df = pd.read_csv('KSA_Renewables_Cleaned.csv')
        print(f"\n✓ Data loaded successfully")
        print(f"  - Shape: {df.shape}")
        print(f"  - Columns: {list(df.columns)}")
        print(f"\nFirst 5 rows:")
        print(df.head())
        
        print(f"\nProject Type Distribution:")
        print(df['Type'].value_counts())
        
        return True
    except FileNotFoundError:
        print("\n❌ Error: Data file not found")
        return False
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        return False


if __name__ == "__main__":
    # Test data loading
    data_ok = test_data_loading()
    
    # Test model predictions
    if data_ok:
        model_ok = test_model_predictions()
        
        if model_ok:
            print("\n" + "🎉" * 20)
            print("ALL TESTS PASSED!")
            print("🎉" * 20)
        else:
            print("\n⚠️  Model testing failed")
    else:
        print("\n⚠️  Data loading failed")
