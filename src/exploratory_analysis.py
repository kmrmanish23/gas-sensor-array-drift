"""
Exploratory Data Analysis Module for Gas Sensor Array Drift Dataset

This module provides functions for comprehensive EDA including
visualization of sensor drift, class distributions, and correlations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from typing import List, Optional


class GasSensorEDA:
    """
    Exploratory Data Analysis class for gas sensor data.
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize EDA with dataset.
        
        Args:
            df: DataFrame containing the gas sensor data
        """
        self.df = df
        self.feature_cols = [f'feature_{i}' for i in range(1, 129)]
    
    def dataset_overview(self) -> None:
        """Print basic dataset information and statistics."""
        print("=" * 50)
        print("DATASET OVERVIEW")
        print("=" * 50)
        print(f"Dataset Shape: {self.df.shape}")
        print(f"\nColumn Types:")
        print(self.df.dtypes.value_counts())
        
        print(f"\nBasic Statistics (first 5 features):")
        display(self.df[self.feature_cols[:5]].describe())
        
        print(f"\nGas Classes: {sorted(self.df['gas_class'].unique())}")
        print(f"Batch IDs: {sorted(self.df['batch_id'].unique())}")
        print(f"Concentration Range: {self.df['concentration'].min():.1f} - {self.df['concentration'].max():.1f} ppmv")
    
    def plot_gas_class_distribution(self, figsize: tuple = (6, 4), 
                                   save_path: Optional[str] = None) -> None:
        """
        Plot distribution of gas classes.
        
        Args:
            figsize: Figure size
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=figsize)
        class_counts = self.df['gas_class'].value_counts().sort_index()
        class_counts.plot(kind='bar')
        plt.xlabel("Gas Class")
        plt.ylabel("Number of Samples")
        plt.title("Gas Class Distribution")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_concentration_distribution(self, bins: int = 30, 
                                       figsize: tuple = (6, 4),
                                       save_path: Optional[str] = None) -> None:
        """
        Plot distribution of gas concentrations.
        
        Args:
            bins: Number of histogram bins
            figsize: Figure size
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=figsize)
        plt.hist(self.df['concentration'], bins=bins, alpha=0.7, edgecolor='black')
        plt.xlabel("Concentration (ppmv)")
        plt.ylabel("Frequency")
        plt.title("Gas Concentration Distribution")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_samples_per_batch(self, figsize: tuple = (6, 4),
                              save_path: Optional[str] = None) -> None:
        """
        Plot number of samples per batch.
        
        Args:
            figsize: Figure size
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=figsize)
        batch_counts = self.df['batch_id'].value_counts().sort_index()
        batch_counts.plot(kind='bar')
        plt.xlabel("Batch ID")
        plt.ylabel("Number of Samples")
        plt.title("Samples per Batch")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_mean_feature_drift(self, feature_ids: Optional[List[int]] = None,
                               figsize: tuple = (8, 5),
                               save_path: Optional[str] = None) -> None:
        """
        Plot mean sensor feature drift across batches.
        
        Args:
            feature_ids: List of feature IDs to plot (default: [1, 10, 25, 50])
            figsize: Figure size
            save_path: Optional path to save the plot
        """
        if feature_ids is None:
            feature_ids = [1, 10, 25, 50]
        
        mean_df = self.df.groupby('batch_id')[
            [f'feature_{i}' for i in feature_ids]
        ].mean()
        
        plt.figure(figsize=figsize)
        for col in mean_df.columns:
            plt.plot(mean_df.index, mean_df[col], marker='o', label=col)
        
        plt.xlabel("Batch ID")
        plt.ylabel("Mean Feature Value")
        plt.title("Mean Sensor Feature Drift Across Batches")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_feature_correlation(self, n_features: int = 15,
                                figsize: tuple = (10, 8),
                                save_path: Optional[str] = None) -> None:
        """
        Plot correlation heatmap for selected features.
        
        Args:
            n_features: Number of features to include in heatmap
            figsize: Figure size
            save_path: Optional path to save the plot
        """
        features = self.feature_cols[:n_features]
        corr = self.df[features].corr()
        
        plt.figure(figsize=figsize)
        sns.heatmap(corr, cmap='coolwarm', center=0, 
                   square=True, annot=False, cbar_kws={'shrink': 0.8})
        plt.title(f"Feature Correlation Heatmap (First {n_features} Features)")
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_pca_drift(self, figsize: tuple = (7, 5),
                      save_path: Optional[str] = None) -> None:
        """
        Plot PCA visualization of sensor drift.
        
        Args:
            figsize: Figure size
            save_path: Optional path to save the plot
        """
        pca = PCA(n_components=2)
        components = pca.fit_transform(self.df[self.feature_cols])
        
        plt.figure(figsize=figsize)
        scatter = plt.scatter(
            components[:, 0],
            components[:, 1],
            c=self.df['batch_id'],
            cmap='viridis',
            s=10,
            alpha=0.7
        )
        plt.colorbar(scatter, label='Batch ID')
        plt.xlabel(f"PCA Component 1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
        plt.ylabel(f"PCA Component 2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
        plt.title("PCA Visualization of Sensor Drift")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_batch_class_heatmap(self, figsize: tuple = (10, 6),
                                save_path: Optional[str] = None) -> None:
        """
        Plot heatmap of class distribution across batches.
        
        Args:
            figsize: Figure size
            save_path: Optional path to save the plot
        """
        # Create contingency table
        batch_class_counts = pd.crosstab(
            self.df['batch_id'], 
            self.df['gas_class'],
            normalize='index'  # Normalize by batch
        )
        
        plt.figure(figsize=figsize)
        sns.heatmap(batch_class_counts, annot=True, fmt='.2f', 
                   cmap='YlOrRd', cbar_kws={'label': 'Proportion'})
        plt.xlabel("Gas Class")
        plt.ylabel("Batch ID")
        plt.title("Class Distribution Proportions Across Batches")
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_eda_report(self, output_dir: str = "eda_plots") -> None:
        """
        Generate a comprehensive EDA report with all plots.
        
        Args:
            output_dir: Directory to save plots
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print("Generating comprehensive EDA report...")
        
        # Generate all plots
        self.dataset_overview()
        self.plot_gas_class_distribution(save_path=f"{output_dir}/gas_class_distribution.png")
        self.plot_concentration_distribution(save_path=f"{output_dir}/concentration_distribution.png")
        self.plot_samples_per_batch(save_path=f"{output_dir}/samples_per_batch.png")
        self.plot_mean_feature_drift(save_path=f"{output_dir}/feature_drift.png")
        self.plot_feature_correlation(save_path=f"{output_dir}/feature_correlation.png")
        self.plot_pca_drift(save_path=f"{output_dir}/pca_drift.png")
        self.plot_batch_class_heatmap(save_path=f"{output_dir}/batch_class_heatmap.png")
        
        print(f"EDA report generated. Plots saved to {output_dir}/")
    
    def analyze_drift_patterns(self) -> dict:
        """
        Analyze drift patterns and return summary statistics.
        
        Returns:
            Dictionary containing drift analysis results
        """
        drift_analysis = {}
        
        # Feature-wise drift analysis
        feature_drift = {}
        for feature in self.feature_cols[:10]:  # Analyze first 10 features
            batch_means = self.df.groupby('batch_id')[feature].mean()
            drift_trend = np.polyfit(range(len(batch_means)), batch_means, 1)[0]
            feature_drift[feature] = drift_trend
        
        drift_analysis['feature_drift_trends'] = feature_drift
        
        # Class distribution changes
        class_drift = {}
        for gas_class in sorted(self.df['gas_class'].unique()):
            class_data = self.df[self.df['gas_class'] == gas_class]
            batch_proportions = class_data.groupby('batch_id').size() / self.df.groupby('batch_id').size()
            class_drift[f'class_{gas_class}'] = {
                'mean_proportion': batch_proportions.mean(),
                'std_proportion': batch_proportions.std(),
                'trend': np.polyfit(range(len(batch_proportions)), batch_proportions, 1)[0]
            }
        
        drift_analysis['class_distribution_drift'] = class_drift
        
        return drift_analysis
