"""
Question 2: Basic Social Network Analysis
Analyzes Caltech, MIT, and Johns Hopkins networks
"""

import sys
from pathlib import Path
import numpy as np
import networkx as nx

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from data_loader import Facebook100Loader
from utils import PlotUtils, StatsUtils

# Universities to analyze
UNIVERSITIES = ['Caltech36', 'MIT8', 'Johns Hopkins55']


def analyze_network(name: str, G: nx.Graph, results_dir: Path):
    """
    Perform basic analysis on a network
    
    Args:
        name: Network name
        G: NetworkX graph
        results_dir: Directory to save results
    """
    print(f"\nAnalyzing {name}...")
    
    # 1. Plot degree distribution
    print("  • Plotting degree distribution...")
    save_path = results_dir / f"{name}_degree_dist.png"
    PlotUtils.plot_degree_distribution(G, title=f"{name} Degree Distribution", 
                                      save_path=save_path)
    
    # 2. Calculate clustering coefficients and edge density
    print("  • Calculating clustering coefficients and edge density...")
    global_clustering = nx.transitivity(G)
    avg_local_clustering = nx.average_clustering(G)
    edge_density = nx.density(G)

    print(f"    Global Clustering Coefficient: {global_clustering:.4f}")
    print(f"    Mean Local Clustering Coefficient: {avg_local_clustering:.4f}")
    print(f"    Difference: {abs(global_clustering - avg_local_clustering):.4f}")
    print(f"    Edge Density: {edge_density:.6f}")

    # Check if network is sparse (density < 0.1 is typically considered sparse)
    is_sparse = "Yes (sparse)" if edge_density < 0.1 else "No (dense)"
    print(f"    Is Sparse?: {is_sparse}")
    
    # 3. Create scatter plot: degree vs local clustering coefficient
    print("  • Creating degree vs clustering scatter plot...")
    degrees = []
    local_clusterings = []
    
    for node in G.nodes():
        degrees.append(G.degree(node))
        local_clusterings.append(nx.clustering(G, node))
    
    degrees = np.array(degrees)
    local_clusterings = np.array(local_clusterings)
    
    save_path = results_dir / f"{name}_degree_vs_clustering.png"
    PlotUtils.plot_scatter(
        degrees, local_clusterings,
        xlabel="Degree",
        ylabel="Local Clustering Coefficient",
        title=f"{name}: Degree vs Local Clustering",
        save_path=save_path,
        alpha=0.4
    )
    
    return {
        'name': name,
        'n_nodes': G.number_of_nodes(),
        'n_edges': G.number_of_edges(),
        'avg_degree': np.mean(degrees),
        'global_clustering': global_clustering,
        'avg_local_clustering': avg_local_clustering,
        'edge_density': edge_density,
        'is_sparse': is_sparse,
        'max_degree': np.max(degrees),
        'min_degree': np.min(degrees)
    }


def main():
    """Main analysis function"""
    print("=" * 70)
    print("Question 2: Basic Social Network Analysis")
    print("=" * 70)
    
    # Initialize loader
    loader = Facebook100Loader()
    
    # Check for available networks
    available = loader.get_available_networks()
    print(f"\nAvailable networks: {available}")
    
    if not available:
        print("\n⚠ ERROR: No .mat files found in data/ directory!")
        print("Please download the dataset first. See DATA_DOWNLOAD.md for instructions.")
        print("\nFor testing purposes, you can:")
        print("  1. Download the required .mat files")
        print("  2. Place them in the data/ directory")
        print("  3. Run this script again")
        return
    
    # Create results directory
    results_dir = PlotUtils.ensure_results_dir('q2')
    print(f"\nResults will be saved to: {results_dir}")
    
    # Load networks
    print("\n" + "-" * 70)
    print("Loading Networks")
    print("-" * 70)
    
    networks = {}
    for uni_name in UNIVERSITIES:
        result = loader.load_network(uni_name)
        if result is not None:
            G, attrs = result
            networks[uni_name] = G
            print(f"✓ {uni_name}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        else:
            print(f"✗ {uni_name}: Not found or failed to load")
            print(f"  Expected file: data/{uni_name}.mat")
    
    if not networks:
        print("\n⚠ ERROR: Could not load any of the required networks!")
        print("Required files:")
        for uni in UNIVERSITIES:
            print(f"  - data/{uni}.mat")
        return
    
    # Analyze each network
    print("\n" + "-" * 70)
    print("Performing Analysis")
    print("-" * 70)
    
    results = []
    for uni_name, G in networks.items():
        result = analyze_network(uni_name, G, results_dir)
        results.append(result)
    
    # Print summary table
    print("\n" + "=" * 90)
    print("Summary Results")
    print("=" * 90)
    print(f"{'University':<20} {'Nodes':>8} {'Edges':>10} {'Avg Deg':>10} {'Global CC':>10} {'Local CC':>10} {'Density':>12}")
    print("-" * 90)

    for r in results:
        print(f"{r['name']:<20} {r['n_nodes']:>8} {r['n_edges']:>10} "
              f"{r['avg_degree']:>10.2f} {r['global_clustering']:>10.4f} "
              f"{r['avg_local_clustering']:>10.4f} {r['edge_density']:>12.6f}")

    # Print sparsity analysis
    print("\n" + "-" * 90)
    print("Sparsity Analysis:")
    for r in results:
        print(f"  {r['name']}: {r['is_sparse']}")
    
    print("\n✓ Analysis complete! Results saved to:", results_dir)
    print("\nGenerated files:")
    for uni in networks.keys():
        print(f"  - {uni}_degree_dist.png")
        print(f"  - {uni}_degree_vs_clustering.png")


if __name__ == "__main__":
    main()
