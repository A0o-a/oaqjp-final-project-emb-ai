#!/usr/bin/env python3
"""
Simple prediction script for renewable energy project classification
Usage: python3 predict.py --region Riyadh --capacity 2.5 --year 2023
"""

import argparse
import joblib
import pandas as pd
import sys

def load_model():
    """Load the trained model and preprocessors"""
    try:
        model = joblib.load('Models/rf_type_classifier_tuned.joblib')
        le_region = joblib.load('Models/region_encoder.joblib')
        scaler = joblib.load('Models/scaler.joblib')
        return model, le_region, scaler
    except FileNotFoundError:
        print("❌ Error: Model files not found!")
        print("Please run 'python3 renewable_energy_classifier.py' first to train the model.")
        sys.exit(1)

def predict_project(region, capacity_gw, tendering_year):
    """Make a prediction for a renewable energy project"""
    
    # Load model
    model, le_region, scaler = load_model()
    
    # Check if region is valid
    available_regions = list(le_region.classes_)
    if region not in available_regions:
        print(f"❌ Error: Invalid region '{region}'")
        print(f"Available regions: {', '.join(available_regions)}")
        sys.exit(1)
    
    # Prepare input data
    input_data = pd.DataFrame({
        'Region': [region],
        'Capacity_GW': [capacity_gw],
        'Tendering_Year': [tendering_year]
    })
    
    # Preprocess
    input_data['Region_encoded'] = le_region.transform(input_data['Region'])
    input_data = input_data.drop('Region', axis=1)
    numerical_features = ['Capacity_GW', 'Tendering_Year']
    input_data[numerical_features] = scaler.transform(input_data[numerical_features])
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    
    return prediction, probability

def main():
    parser = argparse.ArgumentParser(
        description='Predict renewable energy project type (Solar or Wind)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 predict.py --region Riyadh --capacity 2.5 --year 2023
  python3 predict.py -r Makkah -c 1.2 -y 2022
  python3 predict.py --list-regions

Available regions:
  Al-Qassim, Aseer, Eastern, Hail, Jazan, Madinah, Makkah, Riyadh
        """
    )
    
    parser.add_argument('-r', '--region', type=str, help='Project region')
    parser.add_argument('-c', '--capacity', type=float, help='Project capacity in GW')
    parser.add_argument('-y', '--year', type=int, help='Tendering year')
    parser.add_argument('--list-regions', action='store_true', help='List available regions')
    
    args = parser.parse_args()
    
    # List regions if requested
    if args.list_regions:
        try:
            _, le_region, _ = load_model()
            print("Available regions:")
            for region in le_region.classes_:
                print(f"  - {region}")
        except:
            print("Error loading model")
        sys.exit(0)
    
    # Validate arguments
    if not all([args.region, args.capacity, args.year]):
        parser.print_help()
        sys.exit(1)
    
    # Make prediction
    print("=" * 60)
    print("RENEWABLE ENERGY PROJECT TYPE PREDICTION")
    print("=" * 60)
    print(f"\nInput Parameters:")
    print(f"  Region: {args.region}")
    print(f"  Capacity: {args.capacity} GW")
    print(f"  Tendering Year: {args.year}")
    
    prediction, probability = predict_project(args.region, args.capacity, args.year)
    
    print(f"\nPrediction Results:")
    print(f"  → Project Type: {prediction}")
    print(f"  → Confidence:")
    print(f"     Solar: {probability[0]:.2%}")
    print(f"     Wind:  {probability[1]:.2%}")
    
    # Visual confidence bar
    solar_bar = '█' * int(probability[0] * 40)
    wind_bar = '█' * int(probability[1] * 40)
    print(f"\n  Visual Confidence:")
    print(f"     Solar: {solar_bar}")
    print(f"     Wind:  {wind_bar}")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
