# KSA Renewable Energy Project Classifier

A machine learning project that classifies Saudi Arabian renewable energy projects as either **Solar** or **Wind** based on project features.

## 🎯 Project Overview

This project uses Random Forest classification to predict the type of renewable energy project (Solar vs Wind) based on:
- **Region**: Geographic location in Saudi Arabia
- **Capacity (GW)**: Project capacity in gigawatts
- **Tendering Year**: Year the project was tendered

## 📁 Project Structure

```
/vercel/sandbox/
├── renewable_energy_classifier.py  # Main classifier script
├── KSA_Renewables_Cleaned.csv     # Dataset (sample or actual)
├── Models/                         # Trained models
│   ├── rf_type_classifier.joblib
│   ├── rf_type_classifier_tuned.joblib
│   ├── region_encoder.joblib
│   └── scaler.joblib
└── Results/                        # Training results
    ├── train_log.txt
    ├── hyperparam_results.txt
    └── plots/
        ├── eda_analysis.png
        ├── feature_distributions.png
        ├── base_model_performance.png
        ├── tuned_model_performance.png
        ├── hyperparameter_tuning_results.png
        └── model_comparison.png
```

## 🚀 Getting Started

### Prerequisites

```bash
python3 -m pip install pandas numpy matplotlib seaborn scikit-learn joblib openpyxl python-docx
```

### Running the Classifier

```bash
python3 renewable_energy_classifier.py
```

The script will:
1. Load and clean the data
2. Create exploratory data analysis (EDA) plots
3. Train a base Random Forest model
4. Perform hyperparameter tuning using GridSearchCV
5. Generate comprehensive performance visualizations
6. Save trained models and results

## 📊 Features

### Data Processing
- Automatic data cleaning and preprocessing
- Label encoding for categorical features (Region)
- Standard scaling for numerical features
- Train-test split with stratification

### Model Training
- **Base Model**: Random Forest with default parameters
- **Tuned Model**: GridSearchCV optimization across 216 parameter combinations
- 5-fold cross-validation
- Feature importance analysis

### Visualizations
1. **EDA Analysis**: Project type distribution, capacity by type, regional distribution, tendering year trends
2. **Feature Distributions**: Capacity and tendering year distributions by project type
3. **Model Performance**: Confusion matrix, feature importance, prediction probabilities, metrics by class
4. **Hyperparameter Tuning**: Top parameter combinations, performance vs parameters, score distribution
5. **Model Comparison**: Base vs tuned model accuracy and feature importance

## 📈 Model Performance

### Base Model
- Uses default Random Forest parameters
- Provides baseline performance metrics
- Feature importance analysis

### Tuned Model
- Optimized hyperparameters:
  - `n_estimators`: [50, 100, 200]
  - `max_depth`: [None, 10, 20, 30]
  - `min_samples_split`: [2, 5, 10]
  - `min_samples_leaf`: [1, 2, 4]
  - `max_features`: ['sqrt', 'log2']

## 🔮 Making Predictions

Use the `predict_new_project()` function to classify new projects:

```python
from renewable_energy_classifier import predict_new_project

# Example prediction
prediction, probability = predict_new_project(
    model_path='rf_type_classifier_tuned.joblib',
    region='Riyadh',
    capacity_gw=2.5,
    tendering_year=2023
)
```

## 📝 Output Files

### Models
- `rf_type_classifier.joblib`: Base trained model
- `rf_type_classifier_tuned.joblib`: Hyperparameter-tuned model
- `region_encoder.joblib`: Label encoder for regions
- `scaler.joblib`: Standard scaler for numerical features

### Results
- `train_log.txt`: Detailed training metrics and performance
- `hyperparam_results.txt`: Hyperparameter tuning results and top combinations

### Plots
All visualizations are saved as high-resolution PNG files (300 DPI) in `Results/plots/`

## 🎓 Key Insights

### Feature Importance
The model identifies which features are most important for classification:
1. **Capacity (GW)**: Most influential feature
2. **Region**: Geographic patterns in project types
3. **Tendering Year**: Temporal trends in renewable energy

### Regional Patterns
Different regions in Saudi Arabia show preferences for different renewable energy types based on:
- Climate conditions (sunny vs windy)
- Geographic characteristics
- Infrastructure availability

## 🔧 Customization

### Using Your Own Data

Replace `KSA_Renewables_Cleaned.csv` with your dataset. Required columns:
- `Type`: Project type (Solar/Wind)
- `Region`: Geographic region
- `Capacity_GW`: Project capacity in gigawatts
- `Tendering_Year`: Year of tendering

### Modifying Features

Edit the `features` list in the `RenewableEnergyClassifier` class:

```python
self.features = ['Region', 'Capacity_GW', 'Tendering_Year']
```

### Adjusting Hyperparameters

Modify the `param_grid` in the `tune_hyperparameters()` method to explore different parameter ranges.

## 📊 Sample Data

If no data file is provided, the script automatically generates sample data with:
- 100 projects (Solar and Wind)
- 8 regions across Saudi Arabia
- Capacity range: 0.1 - 5.0 GW
- Tendering years: 2015 - 2024

## 🤝 Contributing

This project was developed for analyzing renewable energy projects in Saudi Arabia. Contributions and improvements are welcome!

## 📄 License

See LICENSE file for details.

## 🙏 Acknowledgments

- Saudi Arabian renewable energy data sources
- Scikit-learn for machine learning tools
- Matplotlib and Seaborn for visualizations

---

**Note**: The model performance depends on the quality and quantity of training data. For production use, ensure you have a comprehensive and representative dataset of renewable energy projects.
