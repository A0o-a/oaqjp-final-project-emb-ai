#!/usr/bin/env python3
"""
Quick script to view all results and model information
"""

import os
import joblib
import pandas as pd

def print_header(text):
    """Print a formatted header"""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)

def print_section(text):
    """Print a formatted section"""
    print(f"\n{text}")
    print("-" * 70)

def view_results():
    """Display all results and model information"""
    
    print_header("KSA RENEWABLE ENERGY CLASSIFIER - RESULTS SUMMARY")
    
    # 1. Data Overview
    print_section("1. DATASET OVERVIEW")
    try:
        df = pd.read_csv('KSA_Renewables_Cleaned.csv')
        print(f"Total Projects: {len(df)}")
        print(f"Columns: {', '.join(df.columns)}")
        print(f"\nProject Type Distribution:")
        print(df['Type'].value_counts().to_string())
        print(f"\nRegional Distribution (Top 5):")
        print(df['Region'].value_counts().head().to_string())
        print(f"\nCapacity Statistics:")
        print(df['Capacity_GW'].describe().to_string())
    except Exception as e:
        print(f"Error loading data: {e}")
    
    # 2. Model Information
    print_section("2. TRAINED MODELS")
    models_dir = 'Models'
    if os.path.exists(models_dir):
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.joblib')]
        print(f"Available Models: {len(model_files)}")
        for model_file in sorted(model_files):
            size = os.path.getsize(os.path.join(models_dir, model_file)) / 1024
            print(f"  ✓ {model_file} ({size:.1f} KB)")
        
        # Load and display tuned model info
        try:
            print("\nTuned Model Details:")
            model = joblib.load('Models/rf_type_classifier_tuned.joblib')
            print(f"  - Algorithm: {type(model).__name__}")
            print(f"  - Number of Trees: {model.n_estimators}")
            print(f"  - Max Depth: {model.max_depth}")
            print(f"  - Number of Features: {model.n_features_in_}")
            print(f"  - Classes: {', '.join(model.classes_)}")
        except Exception as e:
            print(f"  Error loading model: {e}")
    else:
        print("Models directory not found")
    
    # 3. Training Results
    print_section("3. TRAINING RESULTS")
    if os.path.exists('Results/train_log.txt'):
        with open('Results/train_log.txt', 'r') as f:
            lines = f.readlines()
            # Extract key metrics
            for line in lines:
                if 'Accuracy:' in line or 'Total samples:' in line or 'Training samples:' in line or 'Test samples:' in line:
                    print(f"  {line.strip()}")
        print("\n  Full report: Results/train_log.txt")
    else:
        print("Training log not found")
    
    # 4. Hyperparameter Tuning Results
    print_section("4. HYPERPARAMETER TUNING")
    if os.path.exists('Results/hyperparam_results.txt'):
        with open('Results/hyperparam_results.txt', 'r') as f:
            lines = f.readlines()
            in_best_params = False
            for line in lines:
                if 'BEST PARAMETERS' in line:
                    in_best_params = True
                elif 'Best CV Score:' in line or 'Test Set Accuracy:' in line:
                    print(f"  {line.strip()}")
                    in_best_params = False
                elif in_best_params and ':' in line and not line.startswith('-'):
                    print(f"  {line.strip()}")
        print("\n  Full report: Results/hyperparam_results.txt")
    else:
        print("Hyperparameter results not found")
    
    # 5. Visualizations
    print_section("5. GENERATED VISUALIZATIONS")
    plots_dir = 'Results/plots'
    if os.path.exists(plots_dir):
        plot_files = [f for f in os.listdir(plots_dir) if f.endswith('.png')]
        print(f"Available Plots: {len(plot_files)}")
        for plot_file in sorted(plot_files):
            size = os.path.getsize(os.path.join(plots_dir, plot_file)) / 1024
            print(f"  ✓ {plot_file} ({size:.1f} KB)")
    else:
        print("Plots directory not found")
    
    # 6. Feature Importance
    print_section("6. FEATURE IMPORTANCE")
    try:
        model = joblib.load('Models/rf_type_classifier_tuned.joblib')
        feature_names = ['Capacity_GW', 'Tendering_Year', 'Region_encoded']
        print("Most Important Features:")
        importance_data = list(zip(feature_names, model.feature_importances_))
        importance_data.sort(key=lambda x: x[1], reverse=True)
        for i, (name, importance) in enumerate(importance_data, 1):
            bar = '█' * int(importance * 50)
            print(f"  {i}. {name:20s} {importance:.4f} {bar}")
    except Exception as e:
        print(f"Error loading feature importance: {e}")
    
    # 7. File Structure
    print_section("7. PROJECT STRUCTURE")
    print("""
  /vercel/sandbox/
  ├── renewable_energy_classifier.py  (Main classifier)
  ├── test_predictions.py             (Testing script)
  ├── view_results.py                 (This script)
  ├── KSA_Renewables_Cleaned.csv     (Dataset)
  ├── Models/                         (Trained models)
  │   ├── rf_type_classifier.joblib
  │   ├── rf_type_classifier_tuned.joblib
  │   ├── region_encoder.joblib
  │   └── scaler.joblib
  └── Results/                        (Training results)
      ├── train_log.txt
      ├── hyperparam_results.txt
      └── plots/                      (Visualizations)
          ├── eda_analysis.png
          ├── feature_distributions.png
          ├── base_model_performance.png
          ├── tuned_model_performance.png
          ├── hyperparameter_tuning_results.png
          └── model_comparison.png
    """)
    
    # 8. Quick Commands
    print_section("8. QUICK COMMANDS")
    print("""
  Train new model:
    python3 renewable_energy_classifier.py
  
  Test predictions:
    python3 test_predictions.py
  
  View this summary:
    python3 view_results.py
  
  View training log:
    cat Results/train_log.txt
  
  View hyperparameter results:
    cat Results/hyperparam_results.txt
    """)
    
    print("\n" + "=" * 70)
    print("  For detailed documentation, see PROJECT_README.md")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    view_results()
