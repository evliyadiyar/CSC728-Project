"""
Question 3: Assortativity Analysis
Analyzes assortativity patterns across multiple networks
"""

import sys
from pathlib import Path
import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from data_loader import Facebook100Loader
from utils import PlotUtils, StatsUtils

# Attributes to analyze (from PDF specification)
# (i) student/faculty status
# (ii) major
# (iii) vertex degree - calculated separately
# (iv) dorm/house
# (v) gender
ATTRIBUTES = {
    'status': 'Student/Faculty Status',
    'gender': 'Gender',
    'major': 'Major',
    'dorm': 'Dormitory'
}


def calculate_attribute_assortativity(G: nx.Graph, attribute_name: str, 
                                     is_continuous: bool = False) -> float:
    """
    Calculate assortativity for a given attribute
    
    Args:
        G: NetworkX graph with node attributes
        attribute_name: Name of the attribute
        is_continuous: Whether the attribute is continuous (True) or discrete (False)
        
    Returns:
        Assortativity coefficient (-1 to 1)
    """
    # Check if attribute exists in nodes
    if not any(attribute_name in G.nodes[n] for n in G.nodes()):
        return np.nan
    
    # If attribute is degree, use degree assortativity
    if attribute_name == 'degree':
        return nx.degree_assortativity_coefficient(G)
    
    try:
        if is_continuous:
            # For continuous attributes (like year)
            return nx.numeric_assortativity_coefficient(G, attribute_name)
        else:
            # For discrete attributes (like gender, major, dorm)
            return nx.attribute_assortativity_coefficient(G, attribute_name)
    except:
        # Return NaN if calculation fails (e.g., missing data)
        return np.nan


def analyze_single_network(name: str, G: nx.Graph) -> dict:
    """
    Analyze assortativity for all attributes in a single network
    
    Args:
        name: Network name
        G: NetworkX graph
        
    Returns:
        Dictionary of assortativity values
    """
    results = {
        'network': name,
        'n_nodes': G.number_of_nodes(),
        'n_edges': G.number_of_edges()
    }
    
    # Degree assortativity
    results['degree'] = nx.degree_assortativity_coefficient(G)
    
    # Attribute assortativities
    for attr_key, attr_label in ATTRIBUTES.items():
        is_continuous = (attr_key == 'year')
        assortativity = calculate_attribute_assortativity(G, attr_key, is_continuous)
        results[attr_key] = assortativity
    
    return results


def plot_assortativity_vs_size(df: pd.DataFrame, results_dir: Path):
    """
    Plot assortativity vs network size for each attribute

    Args:
        df: DataFrame with assortativity results
        results_dir: Directory to save plots
    """
    print("\n  • Creating assortativity vs network size plots...")

    # 5 attributes: degree + status, gender, major, dorm
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # Plot for degree + each attribute
    attributes_to_plot = ['degree'] + list(ATTRIBUTES.keys())
    
    for idx, attr in enumerate(attributes_to_plot):
        ax = axes[idx]
        
        # Filter out NaN values
        valid_data = df[['n_nodes', attr]].dropna()
        
        if len(valid_data) > 0:
            ax.scatter(valid_data['n_nodes'], valid_data[attr], 
                      alpha=0.6, s=60, edgecolors='black', linewidths=0.5)
            ax.set_xlabel('Network Size (Number of Nodes)', fontsize=11)
            ax.set_ylabel('Assortativity Coefficient', fontsize=11)
            ax.set_xscale('log')  # Log-linear plot as per PDF requirement
            
            label = ATTRIBUTES.get(attr, attr.capitalize())
            ax.set_title(f'{label}', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.axhline(y=0, color='r', linestyle='--', alpha=0.5, linewidth=1)
        else:
            ax.text(0.5, 0.5, 'No valid data', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{ATTRIBUTES.get(attr, attr.capitalize())}')
    
    # Hide unused subplots
    for idx in range(len(attributes_to_plot), len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    save_path = results_dir / 'assortativity_vs_network_size.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"    Saved: {save_path}")
    plt.close()


def plot_assortativity_distributions(df: pd.DataFrame, results_dir: Path):
    """
    Plot distributions of assortativity values

    Args:
        df: DataFrame with assortativity results
        results_dir: Directory to save plots
    """
    print("\n  • Creating assortativity distribution plots...")

    # 5 attributes: degree + status, gender, major, dorm
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    attributes_to_plot = ['degree'] + list(ATTRIBUTES.keys())
    
    for idx, attr in enumerate(attributes_to_plot):
        ax = axes[idx]
        
        # Filter out NaN values
        valid_data = df[attr].dropna()
        
        if len(valid_data) > 0:
            ax.hist(valid_data, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
            ax.set_xlabel('Assortativity Coefficient', fontsize=11)
            ax.set_ylabel('Frequency', fontsize=11)
            
            label = ATTRIBUTES.get(attr, attr.capitalize())
            ax.set_title(f'{label}', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.axvline(x=0, color='r', linestyle='--', alpha=0.5, linewidth=1)
            
            # Add mean line
            mean_val = valid_data.mean()
            ax.axvline(x=mean_val, color='green', linestyle='-', 
                      alpha=0.7, linewidth=2, label=f'Mean: {mean_val:.3f}')
            ax.legend()
        else:
            ax.text(0.5, 0.5, 'No valid data',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{ATTRIBUTES.get(attr, attr.capitalize())}')

    # Hide unused subplots
    for idx in range(len(attributes_to_plot), len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    save_path = results_dir / 'assortativity_distributions.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"    Saved: {save_path}")
    plt.close()


def main():
    """Main analysis function"""
    print("=" * 70)
    print("Question 3: Assortativity Analysis")
    print("=" * 70)
    
    # Initialize loader
    loader = Facebook100Loader()
    
    # Get all available networks
    available = loader.get_available_networks()
    print(f"\nFound {len(available)} networks in data/ directory")
    
    if not available:
        print("\n⚠ ERROR: No .mat files found in data/ directory!")
        print("Please download the dataset first. See DATA_DOWNLOAD.md for instructions.")
        return
    
    # Create results directory
    results_dir = PlotUtils.ensure_results_dir('q3')
    print(f"Results will be saved to: {results_dir}")
    
    # Analyze all networks
    print("\n" + "-" * 70)
    print("Analyzing Networks")
    print("-" * 70)
    
    all_results = []
    
    for uni_name in available:
        print(f"\nLoading {uni_name}...")
        result = loader.load_network(uni_name)
        
        if result is not None:
            G, attrs = result
            print(f"  Analyzing assortativity...")
            network_results = analyze_single_network(uni_name, G)
            all_results.append(network_results)
            print(f"  ✓ Complete")
        else:
            print(f"  ✗ Failed to load")
    
    if not all_results:
        print("\n⚠ ERROR: Could not analyze any networks!")
        return
    
    # Convert to DataFrame
    df = pd.DataFrame(all_results)
    
    # Save results to CSV
    csv_path = results_dir / 'assortativity_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Saved results to: {csv_path}")
    
    # Create visualizations
    print("\n" + "-" * 70)
    print("Creating Visualizations")
    print("-" * 70)
    
    plot_assortativity_vs_size(df, results_dir)
    plot_assortativity_distributions(df, results_dir)
    
    # Print summary statistics
    print("\n" + "=" * 70)
    print("Summary Statistics")
    print("=" * 70)
    
    for attr in ['degree'] + list(ATTRIBUTES.keys()):
        valid_data = df[attr].dropna()
        if len(valid_data) > 0:
            label = ATTRIBUTES.get(attr, attr.capitalize())
            print(f"\n{label}:")
            print(f"  Mean: {valid_data.mean():.4f}")
            print(f"  Median: {valid_data.median():.4f}")
            print(f"  Std Dev: {valid_data.std():.4f}")
            print(f"  Min: {valid_data.min():.4f}")
            print(f"  Max: {valid_data.max():.4f}")
            print(f"  Valid networks: {len(valid_data)}/{len(df)}")
    
    print("\n✓ Analysis complete!")
    print("\nDiscussion points to consider:")
    print("  • Positive assortativity indicates homophily (similar nodes connect)")
    print("  • Negative assortativity indicates heterophily (dissimilar nodes connect)")
    print("  • Degree assortativity shows if high-degree nodes connect to each other")
    print("  • Attribute assortativity reveals social processes in network formation")


if __name__ == "__main__":
    main()
