"""
Utility functions for network analysis and visualization
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import networkx as nx
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import pandas as pd

# Set style for all plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11


class PlotUtils:
    """Utility class for creating visualizations"""
    
    @staticmethod
    def ensure_results_dir(subdir: str) -> Path:
        """Create results subdirectory if it doesn't exist"""
        results_path = Path("results") / subdir
        results_path.mkdir(parents=True, exist_ok=True)
        return results_path
    
    @staticmethod
    def plot_degree_distribution(G: nx.Graph, title: str = "Degree Distribution", 
                                save_path: Optional[Path] = None, log_scale: bool = True):
        """
        Plot degree distribution of a graph
        
        Args:
            G: NetworkX graph
            title: Plot title
            save_path: Path to save the figure (optional)
            log_scale: Whether to use log-log scale
        """
        degrees = [G.degree(n) for n in G.nodes()]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        ax1.hist(degrees, bins=50, edgecolor='black', alpha=0.7)
        ax1.set_xlabel('Degree')
        ax1.set_ylabel('Frequency')
        ax1.set_title(f'{title} - Histogram')
        ax1.grid(True, alpha=0.3)
        
        # Log-log plot (CCDF)
        if log_scale:
            degree_counts = {}
            for d in degrees:
                degree_counts[d] = degree_counts.get(d, 0) + 1
            
            degrees_sorted = sorted(degree_counts.keys())
            ccdf = []
            total = len(degrees)
            cumsum = 0
            for d in degrees_sorted:
                cumsum += degree_counts[d]
                ccdf.append((total - cumsum) / total)
            
            ax2.loglog(degrees_sorted, ccdf, 'o-', alpha=0.6, markersize=4)
            ax2.set_xlabel('Degree (log scale)')
            ax2.set_ylabel('P(Degree ≥ k) (log scale)')
            ax2.set_title(f'{title} - CCDF (log-log)')
            ax2.grid(True, alpha=0.3, which='both')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  Saved: {save_path}")
        
        plt.close()
    
    @staticmethod
    def plot_scatter(x: np.ndarray, y: np.ndarray, 
                    xlabel: str, ylabel: str, title: str,
                    save_path: Optional[Path] = None,
                    alpha: float = 0.5):
        """
        Create scatter plot
        
        Args:
            x: X-axis data
            y: Y-axis data
            xlabel: X-axis label
            ylabel: Y-axis label
            title: Plot title
            save_path: Path to save the figure (optional)
            alpha: Point transparency
        """
        plt.figure(figsize=(10, 6))
        plt.scatter(x, y, alpha=alpha, s=30, edgecolors='none')
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  Saved: {save_path}")
        
        plt.close()
    
    @staticmethod
    def plot_histogram(data: np.ndarray, title: str,
                      xlabel: str, ylabel: str = "Frequency",
                      bins: int = 30, save_path: Optional[Path] = None):
        """
        Create histogram plot
        
        Args:
            data: Data to plot
            title: Plot title
            xlabel: X-axis label
            ylabel: Y-axis label
            bins: Number of bins
            save_path: Path to save the figure (optional)
        """
        plt.figure(figsize=(10, 6))
        plt.hist(data, bins=bins, edgecolor='black', alpha=0.7)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  Saved: {save_path}")
        
        plt.close()
    
    @staticmethod
    def plot_multiple_histograms(data_dict: Dict[str, np.ndarray], 
                                title: str, xlabel: str,
                                save_path: Optional[Path] = None):
        """
        Plot multiple overlapping histograms
        
        Args:
            data_dict: Dictionary mapping labels to data arrays
            title: Plot title
            xlabel: X-axis label
            save_path: Path to save the figure (optional)
        """
        plt.figure(figsize=(12, 6))
        
        for label, data in data_dict.items():
            plt.hist(data, bins=30, alpha=0.5, label=label, edgecolor='black')
        
        plt.xlabel(xlabel)
        plt.ylabel('Frequency')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  Saved: {save_path}")
        
        plt.close()


class StatsUtils:
    """Utility class for statistical calculations"""
    
    @staticmethod
    def calculate_basic_stats(G: nx.Graph) -> Dict:
        """
        Calculate basic network statistics
        
        Args:
            G: NetworkX graph
            
        Returns:
            Dictionary of statistics
        """
        stats = {
            'n_nodes': G.number_of_nodes(),
            'n_edges': G.number_of_edges(),
            'density': nx.density(G),
            'avg_degree': sum(dict(G.degree()).values()) / G.number_of_nodes() if G.number_of_nodes() > 0 else 0,
        }
        
        # Calculate clustering coefficients
        stats['global_clustering'] = nx.transitivity(G)
        stats['avg_local_clustering'] = nx.average_clustering(G)
        
        return stats
    
    @staticmethod
    def print_network_summary(name: str, G: nx.Graph, attrs: Optional[np.ndarray] = None):
        """
        Print a summary of network statistics
        
        Args:
            name: Network name
            G: NetworkX graph
            attrs: Optional node attributes array
        """
        print(f"\n{'='*60}")
        print(f"Network: {name}")
        print(f"{'='*60}")
        
        stats = StatsUtils.calculate_basic_stats(G)
        
        print(f"Nodes: {stats['n_nodes']:,}")
        print(f"Edges: {stats['n_edges']:,}")
        print(f"Density: {stats['density']:.6f}")
        print(f"Average Degree: {stats['avg_degree']:.2f}")
        print(f"Global Clustering Coefficient: {stats['global_clustering']:.4f}")
        print(f"Average Local Clustering Coefficient: {stats['avg_local_clustering']:.4f}")
        
        if attrs is not None:
            print(f"\nAttribute Matrix Shape: {attrs.shape}")
            print(f"Attributes per node: {attrs.shape[1]}")


class FileUtils:
    """Utility class for file operations"""
    
    @staticmethod
    def save_results_csv(data: pd.DataFrame, filename: str, subdir: str):
        """
        Save results to CSV file
        
        Args:
            data: Pandas DataFrame to save
            filename: Output filename
            subdir: Subdirectory within results/
        """
        results_path = PlotUtils.ensure_results_dir(subdir)
        filepath = results_path / filename
        data.to_csv(filepath, index=False)
        print(f"  Saved: {filepath}")
    
    @staticmethod
    def save_dict_to_file(data: Dict, filename: str, subdir: str):
        """
        Save dictionary to text file
        
        Args:
            data: Dictionary to save
            filename: Output filename
            subdir: Subdirectory within results/
        """
        results_path = PlotUtils.ensure_results_dir(subdir)
        filepath = results_path / filename
        
        with open(filepath, 'w') as f:
            for key, value in data.items():
                f.write(f"{key}: {value}\n")
        
        print(f"  Saved: {filepath}")
