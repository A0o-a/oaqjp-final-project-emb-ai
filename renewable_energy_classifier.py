#!/usr/bin/env python3
"""
Renewable Energy Project Type Classifier
Classifies KSA renewable energy projects as Solar or Wind based on features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

class RenewableEnergyClassifier:
    def __init__(self):
        self.model = None
        self.le_region = LabelEncoder()
        self.scaler = StandardScaler()
        self.features = ['Region', 'Capacity_GW', 'Tendering_Year']
        self.target = 'Type'
    
    def load_and_clean_data(self, file_path):
        """Load and clean the renewable energy data"""
        print("Loading data...")
        df = pd.read_csv(file_path)
        
        # Display basic info about the dataset
        print(f"Original dataset shape: {df.shape}")
        print(f"Project types: {df['Type'].value_counts()}")
        
        # Filter only Solar and Wind projects
        df = df[df['Type'].isin(['Solar', 'Wind'])]
        print(f"After filtering Solar/Wind: {df.shape}")
        
        # Handle missing values
        df_clean = df.dropna(subset=self.features + [self.target])
        print(f"After removing missing values: {df_clean.shape}")
        
        return df_clean
    
    def preprocess_features(self, df):
        """Preprocess features for model training"""
        X = df[self.features].copy()
        y = df[self.target]
        
        # Encode categorical variables
        X['Region_encoded'] = self.le_region.fit_transform(X['Region'])
        X = X.drop('Region', axis=1)
        
        # Scale numerical features
        numerical_features = ['Capacity_GW', 'Tendering_Year']
        X[numerical_features] = self.scaler.fit_transform(X[numerical_features])
        
        print(f"Final feature set: {list(X.columns)}")
        print(f"Class distribution:\n{y.value_counts()}")
        
        return X, y
    
    def create_eda_plots(self, df):
        """Create Exploratory Data Analysis plots"""
        os.makedirs('Results/plots', exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Exploratory Data Analysis - Renewable Energy Projects', fontsize=16, fontweight='bold')
        
        # Plot 1: Project Type Distribution
        type_counts = df['Type'].value_counts()
        axes[0, 0].pie(type_counts.values, labels=type_counts.index, autopct='%1.1f%%', startangle=90)
        axes[0, 0].set_title('Project Type Distribution')
        
        # Plot 2: Capacity Distribution by Type
        sns.boxplot(data=df, x='Type', y='Capacity_GW', ax=axes[0, 1])
        axes[0, 1].set_title('Capacity Distribution by Project Type')
        axes[0, 1].set_ylabel('Capacity (GW)')
        
        # Plot 3: Regional Distribution
        region_counts = df['Region'].value_counts().head(10)
        sns.barplot(x=region_counts.values, y=region_counts.index, ax=axes[1, 0])
        axes[1, 0].set_title('Top 10 Regions by Project Count')
        axes[1, 0].set_xlabel('Number of Projects')
        
        # Plot 4: Tendering Year Distribution
        year_counts = df['Tendering_Year'].value_counts().sort_index()
        axes[1, 1].plot(year_counts.index, year_counts.values, marker='o', linewidth=2)
        axes[1, 1].set_title('Projects by Tendering Year')
        axes[1, 1].set_xlabel('Tendering Year')
        axes[1, 1].set_ylabel('Number of Projects')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('Results/plots/eda_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ EDA plots saved to Results/plots/eda_analysis.png")
    
    def plot_feature_distributions(self, X, y):
        """Plot feature distributions by class"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle('Feature Distributions by Project Type', fontsize=14, fontweight='bold')
        
        # Convert back to DataFrame for easier plotting
        plot_df = X.copy()
        plot_df['Type'] = y.values
        
        # Capacity distribution
        sns.boxplot(data=plot_df, x='Type', y='Capacity_GW', ax=axes[0])
        axes[0].set_title('Capacity Distribution')
        axes[0].set_ylabel('Capacity (GW)')
        
        # Tendering Year distribution
        sns.boxplot(data=plot_df, x='Type', y='Tendering_Year', ax=axes[1])
        axes[1].set_title('Tendering Year Distribution')
        axes[1].set_ylabel('Tendering Year')
        
        plt.tight_layout()
        plt.savefig('Results/plots/feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Feature distribution plots saved to Results/plots/feature_distributions.png")
    
    def train_base_model(self, X, y, n_estimators=100, max_depth=None, random_state=42):
        """Train the base Random Forest model"""
        print("\nTraining base Random Forest model...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=random_state, stratify=y
        )
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        # Initialize and train the model
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )
        self.model.fit(X_train, y_train)
        
        # Make predictions and calculate metrics
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        class_report = classification_report(y_test, y_pred)
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return {
            'model': self.model,
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'y_pred': y_pred, 'y_pred_proba': y_pred_proba,
            'accuracy': accuracy,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix,
            'feature_importance': feature_importance
        }
    
    def plot_model_performance(self, results, model_name="Base Model"):
        """Plot model performance metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{model_name} Performance Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Confusion Matrix
        cm = results['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                   xticklabels=['Solar', 'Wind'], yticklabels=['Solar', 'Wind'])
        axes[0, 0].set_title('Confusion Matrix')
        axes[0, 0].set_xlabel('Predicted')
        axes[0, 0].set_ylabel('Actual')
        
        # Plot 2: Feature Importance
        importance_df = results['feature_importance']
        sns.barplot(data=importance_df, x='importance', y='feature', ax=axes[0, 1])
        axes[0, 1].set_title('Feature Importance')
        axes[0, 1].set_xlabel('Importance Score')
        
        # Plot 3: Prediction Probabilities
        proba_df = pd.DataFrame({
            'Solar_Probability': results['y_pred_proba'][:, 0],
            'Wind_Probability': results['y_pred_proba'][:, 1],
            'Actual': results['y_test'],
            'Predicted': results['y_pred']
        })
        axes[1, 0].hist([proba_df[proba_df['Actual'] == 'Solar']['Solar_Probability'],
                        proba_df[proba_df['Actual'] == 'Wind']['Solar_Probability']],
                       bins=20, alpha=0.7, label=['Solar', 'Wind'], color=['blue', 'red'])
        axes[1, 0].set_title('Prediction Probability Distribution')
        axes[1, 0].set_xlabel('Solar Probability')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()
        axes[1, 0].axvline(x=0.5, color='black', linestyle='--', alpha=0.7)
        
        # Plot 4: Accuracy by Class
        precision, recall, fscore, support = precision_recall_fscore_support(
            results['y_test'], results['y_pred'], labels=['Solar', 'Wind']
        )
        metrics_df = pd.DataFrame({
            'Metric': ['Precision', 'Recall', 'F1-Score'] * 2,
            'Score': np.concatenate([precision, recall, fscore]),
            'Class': ['Solar'] * 3 + ['Wind'] * 3
        })
        sns.barplot(data=metrics_df, x='Metric', y='Score', hue='Class', ax=axes[1, 1])
        axes[1, 1].set_title('Performance Metrics by Class')
        axes[1, 1].set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig(f'Results/plots/{model_name.lower().replace(" ", "_")}_performance.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ {model_name} performance plots saved")
    
    def plot_hyperparameter_results(self, grid_results):
        """Plot hyperparameter tuning results"""
        results_df = pd.DataFrame(grid_results)
        
        # Get top 20 results for visualization
        top_results = results_df.nlargest(20, 'mean_test_score')
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Hyperparameter Tuning Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Top parameter combinations
        scores = top_results['mean_test_score'].values
        params_str = [str(p)[:50] + '...' for p in top_results['params']]
        axes[0, 0].barh(range(len(scores)), scores)
        axes[0, 0].set_yticks(range(len(scores)))
        axes[0, 0].set_yticklabels(params_str, fontsize=8)
        axes[0, 0].set_xlabel('Mean Test Score')
        axes[0, 0].set_title('Top 20 Parameter Combinations')
        
        # Plot 2: n_estimators vs performance
        n_est_results = results_df.groupby('param_n_estimators')['mean_test_score'].mean()
        axes[0, 1].plot(n_est_results.index.astype(str), n_est_results.values, marker='o')
        axes[0, 1].set_title('Performance vs n_estimators')
        axes[0, 1].set_xlabel('n_estimators')
        axes[0, 1].set_ylabel('Mean Test Score')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot 3: max_depth vs performance
        max_depth_results = results_df.groupby('param_max_depth')['mean_test_score'].mean()
        axes[1, 0].bar(range(len(max_depth_results)), max_depth_results.values)
        axes[1, 0].set_xticks(range(len(max_depth_results)))
        axes[1, 0].set_xticklabels([str(x) for x in max_depth_results.index], rotation=45)
        axes[1, 0].set_title('Performance vs max_depth')
        axes[1, 0].set_xlabel('max_depth')
        axes[1, 0].set_ylabel('Mean Test Score')
        
        # Plot 4: Score distribution
        axes[1, 1].hist(results_df['mean_test_score'], bins=20, alpha=0.7, edgecolor='black')
        axes[1, 1].axvline(results_df['mean_test_score'].max(), color='red',
                          linestyle='--', label=f'Best: {results_df["mean_test_score"].max():.4f}')
        axes[1, 1].set_title('Score Distribution Across All Trials')
        axes[1, 1].set_xlabel('Mean Test Score')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('Results/plots/hyperparameter_tuning_results.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Hyperparameter tuning plots saved to Results/plots/hyperparameter_tuning_results.png")
    
    def tune_hyperparameters(self, X, y):
        """Perform hyperparameter tuning using GridSearchCV"""
        print("\nStarting hyperparameter tuning...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        }
        
        # Initialize Random Forest
        rf = RandomForestClassifier(random_state=42)
        
        # Perform Grid Search
        print("Performing GridSearchCV (this may take a while)...")
        grid_search = GridSearchCV(
            estimator=rf,
            param_grid=param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        grid_search.fit(X_train, y_train)
        
        # Get best model
        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test)
        y_pred_proba = best_model.predict_proba(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)
        
        # Feature importance for best model
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return {
            'best_model': best_model,
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'test_accuracy': test_accuracy,
            'grid_results': grid_search.cv_results_,
            'feature_importance': feature_importance,
            'y_test': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
    
    def plot_comparison(self, base_results, tuned_results):
        """Plot comparison between base and tuned models"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle('Base vs Tuned Model Comparison', fontsize=14, fontweight='bold')
        
        # Plot 1: Accuracy comparison
        models = ['Base Model', 'Tuned Model']
        accuracies = [base_results['accuracy'], tuned_results['test_accuracy']]
        bars = axes[0].bar(models, accuracies, color=['skyblue', 'lightcoral'])
        axes[0].set_ylabel('Accuracy')
        axes[0].set_title('Model Accuracy Comparison')
        axes[0].set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, accuracy in zip(bars, accuracies):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{accuracy:.4f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Feature importance comparison
        base_importance = base_results['feature_importance'].set_index('feature')['importance']
        tuned_importance = tuned_results['feature_importance'].set_index('feature')['importance']
        importance_df = pd.DataFrame({
            'Base Model': base_importance,
            'Tuned Model': tuned_importance
        })
        importance_df.plot(kind='bar', ax=axes[1])
        axes[1].set_title('Feature Importance Comparison')
        axes[1].set_ylabel('Importance Score')
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig('Results/plots/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Model comparison plot saved to Results/plots/model_comparison.png")
    
    def save_model(self, model, filename):
        """Save model and preprocessing objects"""
        os.makedirs('Models', exist_ok=True)
        joblib.dump(model, f'Models/{filename}')
        print(f"✓ Model saved to Models/{filename}")
    
    def save_preprocessing_objects(self):
        """Save preprocessing objects"""
        joblib.dump(self.le_region, 'Models/region_encoder.joblib')
        joblib.dump(self.scaler, 'Models/scaler.joblib')
        print("✓ Preprocessing objects saved")
    
    def save_training_log(self, results, filename):
        """Save training results to log file"""
        os.makedirs('Results', exist_ok=True)
        with open(f'Results/{filename}', 'w') as f:
            f.write("RANDOM FOREST CLASSIFIER TRAINING LOG\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Training Date: {pd.Timestamp.now()}\n\n")
            
            f.write("DATASET INFORMATION\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total samples: {results['X_train'].shape[0] + results['X_test'].shape[0]}\n")
            f.write(f"Training samples: {results['X_train'].shape[0]}\n")
            f.write(f"Test samples: {results['X_test'].shape[0]}\n")
            f.write(f"Features: {list(results['X_train'].columns)}\n\n")
            
            f.write("MODEL PARAMETERS\n")
            f.write("-" * 20 + "\n")
            f.write(f"n_estimators: 100\n")
            f.write(f"max_depth: None\n")
            f.write(f"random_state: 42\n\n")
            
            f.write("PERFORMANCE METRICS\n")
            f.write("-" * 20 + "\n")
            f.write(f"Accuracy: {results['accuracy']:.4f}\n\n")
            
            f.write("CLASSIFICATION REPORT\n")
            f.write("-" * 20 + "\n")
            f.write(results['classification_report'] + "\n\n")
            
            f.write("CONFUSION MATRIX\n")
            f.write("-" * 20 + "\n")
            f.write(np.array2string(results['confusion_matrix']) + "\n\n")
            
            f.write("FEATURE IMPORTANCE\n")
            f.write("-" * 20 + "\n")
            f.write(results['feature_importance'].to_string(index=False))
        
        print(f"✓ Training log saved to Results/{filename}")
    
    def save_hyperparam_results(self, results, filename):
        """Save hyperparameter tuning results"""
        with open(f'Results/{filename}', 'w') as f:
            f.write("HYPERPARAMETER TUNING RESULTS\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Tuning Date: {pd.Timestamp.now()}\n\n")
            
            f.write("BEST PARAMETERS\n")
            f.write("-" * 20 + "\n")
            for param, value in results['best_params'].items():
                f.write(f"{param}: {value}\n")
            
            f.write(f"\nBest CV Score: {results['best_score']:.4f}\n")
            f.write(f"Test Set Accuracy: {results['test_accuracy']:.4f}\n\n")
            
            f.write("TOP 10 PARAMETER COMBINATIONS\n")
            f.write("-" * 30 + "\n")
            results_df = pd.DataFrame(results['grid_results'])
            top_results = results_df.nlargest(10, 'mean_test_score')[
                ['mean_test_score', 'std_test_score', 'params']
            ]
            for i, (idx, row) in enumerate(top_results.iterrows(), 1):
                f.write(f"\n{i}. Score: {row['mean_test_score']:.4f} (±{row['std_test_score']:.4f})\n")
                f.write(f"   Parameters: {row['params']}\n")
            
            f.write("\nBEST MODEL FEATURE IMPORTANCE\n")
            f.write("-" * 30 + "\n")
            f.write(results['feature_importance'].to_string(index=False))
        
        print(f"✓ Hyperparameter results saved to Results/{filename}")


def predict_new_project(model_path, region, capacity_gw, tendering_year):
    """Utility function to make predictions on new projects"""
    try:
        # Load model and preprocessing objects
        model = joblib.load(f'Models/{model_path}')
        le_region = joblib.load('Models/region_encoder.joblib')
        scaler = joblib.load('Models/scaler.joblib')
        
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
        
        print(f"Prediction: {prediction}")
        print(f"Probabilities: Solar: {probability[0]:.3f}, Wind: {probability[1]:.3f}")
        
        return prediction, probability
    except Exception as e:
        print(f"Prediction error: {e}")
        return None, None


def main():
    """Main execution function"""
    print("=" * 60)
    print("RENEWABLE ENERGY PROJECT TYPE CLASSIFIER")
    print("=" * 60)
    
    # Initialize classifier
    classifier = RenewableEnergyClassifier()
    
    try:
        # Step 1: Load and preprocess data
        df = classifier.load_and_clean_data('KSA_Renewables_Cleaned.csv')
        
        # Create EDA plots
        classifier.create_eda_plots(df)
        
        X, y = classifier.preprocess_features(df)
        classifier.plot_feature_distributions(X, y)
        
        # Step 2: Train base model
        base_results = classifier.train_base_model(X, y)
        classifier.save_model(base_results['model'], 'rf_type_classifier.joblib')
        classifier.save_preprocessing_objects()
        classifier.save_training_log(base_results, 'train_log.txt')
        classifier.plot_model_performance(base_results, "Base Model")
        
        print(f"\n{'='*60}")
        print("BASE MODEL RESULTS")
        print(f"{'='*60}")
        print(f"Accuracy: {base_results['accuracy']:.4f}")
        print("\nFeature Importance:")
        print(base_results['feature_importance'])
        
        # Step 3: Hyperparameter tuning
        tune_results = classifier.tune_hyperparameters(X, y)
        classifier.save_model(tune_results['best_model'], 'rf_type_classifier_tuned.joblib')
        classifier.save_hyperparam_results(tune_results, 'hyperparam_results.txt')
        classifier.plot_hyperparameter_results(tune_results['grid_results'])
        classifier.plot_model_performance(tune_results, "Tuned Model")
        
        print(f"\n{'='*60}")
        print("HYPERPARAMETER TUNING RESULTS")
        print(f"{'='*60}")
        print(f"Best Parameters: {tune_results['best_params']}")
        print(f"Best CV Score: {tune_results['best_score']:.4f}")
        print(f"Test Accuracy: {tune_results['test_accuracy']:.4f}")
        print("\nBest Model Feature Importance:")
        print(tune_results['feature_importance'])
        
        # Step 4: Compare results
        classifier.plot_comparison(base_results, tune_results)
        
        print(f"\n{'='*60}")
        print("FINAL COMPARISON")
        print(f"{'='*60}")
        print(f"Base Model Accuracy: {base_results['accuracy']:.4f}")
        print(f"Tuned Model Accuracy: {tune_results['test_accuracy']:.4f}")
        improvement = tune_results['test_accuracy'] - base_results['accuracy']
        print(f"Improvement: {improvement:+.4f}")
        
        # Summary of files created
        print(f"\n{'='*60}")
        print("FILES CREATED")
        print(f"{'='*60}")
        print("Models/")
        print("  - rf_type_classifier.joblib (base model)")
        print("  - rf_type_classifier_tuned.joblib (tuned model)")
        print("  - region_encoder.joblib")
        print("  - scaler.joblib")
        print("\nResults/")
        print("  - train_log.txt")
        print("  - hyperparam_results.txt")
        print("\nResults/plots/")
        print("  - eda_analysis.png")
        print("  - feature_distributions.png")
        print("  - base_model_performance.png")
        print("  - tuned_model_performance.png")
        print("  - hyperparameter_tuning_results.png")
        print("  - model_comparison.png")
        
    except FileNotFoundError:
        print("\n❌ Error: Could not find 'KSA_Renewables_Cleaned.csv'")
        print("Please ensure the data file is in the current directory")
        print("\nCreating sample data for demonstration...")
        create_sample_data()
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


def create_sample_data():
    """Create sample data if the actual data file is not available"""
    print("\nGenerating sample renewable energy dataset...")
    
    np.random.seed(42)
    n_samples = 100
    
    regions = ['Riyadh', 'Makkah', 'Eastern', 'Aseer', 'Madinah', 'Al-Qassim', 'Jazan', 'Hail']
    types = ['Solar', 'Wind']
    
    data = {
        'project_name': [f'Project_{i}' for i in range(n_samples)],
        'Type': np.random.choice(types, n_samples),
        'Region': np.random.choice(regions, n_samples),
        'Capacity_GW': np.random.uniform(0.1, 5.0, n_samples),
        'Tendering_Year': np.random.randint(2015, 2025, n_samples),
        'Expected_Commissioning_Year': np.random.randint(2016, 2026, n_samples),
        'Status': np.random.choice(['Installed', 'Under Construction', 'Tendered'], n_samples)
    }
    
    df = pd.DataFrame(data)
    df.to_csv('KSA_Renewables_Cleaned.csv', index=False)
    print("✓ Sample data created: KSA_Renewables_Cleaned.csv")
    print(f"  - {n_samples} samples")
    print(f"  - Features: {list(df.columns)}")
    print("\nYou can now run the classifier with this sample data.")


if __name__ == "__main__":
    main()
