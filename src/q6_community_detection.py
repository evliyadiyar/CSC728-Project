"""
Question 6: Community Detection
Research question formulation and validation using community detection
"""

import sys
from pathlib import Path
import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List
import community as community_louvain  # python-louvain package
from collections import Counter
from sklearn.metrics import normalized_mutual_info_score

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from data_loader import Facebook100Loader
from utils import PlotUtils


# Research Question and Hypothesis
RESEARCH_QUESTION = """
Do students in the same major tend to form distinct communities 
within university Facebook networks?
"""

HYPOTHESIS = """
Communities detected using network structure will significantly align 
with student majors, indicating homophily-based group formation where 
students preferentially connect with others in their major.
"""


def detect_communities_louvain(G: nx.Graph) -> Dict[int, int]:
    """
    Detect communities using Louvain algorithm
    
    Args:
        G: NetworkX graph
        
    Returns:
        Dictionary mapping node to community ID
    """
    try:
        partition = community_louvain.best_partition(G)
        return partition
    except:
        print("  ⚠ Warning: Could not import python-louvain package")
        print("  Install with: pip install python-louvain")
        # Fallback: use connected components
        communities = {}
        for i, component in enumerate(nx.connected_components(G)):
            for node in component:
                communities[node] = i
        return communities


def extract_attribute_labels(G: nx.Graph, attribute_name: str) -> Dict[int, int]:
    """
    Extract attribute labels from graph nodes
    
    Args:
        G: NetworkX graph
        attribute_name: Name of the attribute
        
    Returns:
        Dictionary mapping node to attribute value
    """
    labels = {}
    for node in G.nodes():
        if attribute_name in G.nodes[node]:
            value = G.nodes[node][attribute_name]
            # Skip missing values
            if value not in [0, np.nan] and not pd.isna(value):
                labels[node] = int(value)
    return labels


def calculate_nmi(communities: Dict[int, int], 
                 ground_truth: Dict[int, int]) -> float:
    """
    Calculate Normalized Mutual Information between communities and ground truth
    
    Args:
        communities: Detected communities
        ground_truth: Ground truth labels
        
    Returns:
        NMI score (0 to 1)
    """
    # Get common nodes
    common_nodes = set(communities.keys()) & set(ground_truth.keys())
    
    if len(common_nodes) < 2:
        return 0.0
    
    # Extract labels for common nodes
    comm_labels = [communities[node] for node in common_nodes]
    true_labels = [ground_truth[node] for node in common_nodes]
    
    # Calculate NMI
    nmi = normalized_mutual_info_score(true_labels, comm_labels)
    return nmi


def analyze_community_attribute_alignment(communities: Dict[int, int],
                                         attributes: Dict[int, int]) -> pd.DataFrame:
    """
    Analyze how well communities align with attributes
    
    Args:
        communities: Detected communities
        attributes: Ground truth attributes
        
    Returns:
        DataFrame with alignment statistics
    """
    # Get common nodes
    common_nodes = set(communities.keys()) & set(attributes.keys())
    
    # Group nodes by community
    community_groups = {}
    for node in common_nodes:
        comm = communities[node]
        if comm not in community_groups:
            community_groups[comm] = []
        community_groups[comm].append(attributes[node])
    
    # Analyze each community
    results = []
    for comm_id, attr_values in community_groups.items():
        # Count attribute distribution
        attr_counts = Counter(attr_values)
        total = len(attr_values)
        
        # Find dominant attribute
        if attr_counts:
            dominant_attr, dominant_count = attr_counts.most_common(1)[0]
            purity = dominant_count / total
        else:
            dominant_attr = None
            purity = 0.0
        
        results.append({
            'community': comm_id,
            'size': total,
            'dominant_attribute': dominant_attr,
            'purity': purity,
            'n_attributes': len(attr_counts)
        })
    
    return pd.DataFrame(results)


def visualize_community_structure(G: nx.Graph, communities: Dict[int, int],
                                  attributes: Dict[int, int], 
                                  network_name: str, results_dir: Path):
    """
    Visualize community structure
    
    Args:
        G: NetworkX graph
        communities: Detected communities
        attributes: Ground truth attributes
        network_name: Name of the network
        results_dir: Directory to save plots
    """
    print(f"  • Creating community visualization...")
    
    # Sample nodes if network is too large
    if G.number_of_nodes() > 500:
        print(f"    Network too large ({G.number_of_nodes()} nodes), sampling 500 nodes...")
        sampled_nodes = np.random.choice(list(G.nodes()), 500, replace=False)
        G_vis = G.subgraph(sampled_nodes).copy()
    else:
        G_vis = G
    
    # Get positions using spring layout
    print(f"    Computing layout...")
    pos = nx.spring_layout(G_vis, k=0.5, iterations=50, seed=42)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))
    
    # Plot 1: Colored by detected communities
    node_colors_comm = [communities.get(node, 0) for node in G_vis.nodes()]
    nx.draw_networkx_nodes(G_vis, pos, node_color=node_colors_comm, 
                          node_size=30, cmap='tab20', ax=ax1, alpha=0.7)
    nx.draw_networkx_edges(G_vis, pos, alpha=0.1, ax=ax1)
    ax1.set_title(f'{network_name}: Detected Communities (Louvain)', 
                 fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    # Plot 2: Colored by major attribute
    node_colors_attr = [attributes.get(node, -1) for node in G_vis.nodes()]
    nx.draw_networkx_nodes(G_vis, pos, node_color=node_colors_attr, 
                          node_size=30, cmap='tab20', ax=ax2, alpha=0.7)
    nx.draw_networkx_edges(G_vis, pos, alpha=0.1, ax=ax2)
    ax2.set_title(f'{network_name}: Ground Truth (Major)', 
                 fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    plt.tight_layout()
    save_path = results_dir / f'{network_name}_community_visualization.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"    Saved: {save_path}")
    plt.close()


def analyze_network(network_name: str, G: nx.Graph, results_dir: Path) -> Dict:
    """
    Analyze a single network for community-attribute alignment
    
    Args:
        network_name: Name of the network
        G: NetworkX graph
        results_dir: Directory to save results
        
    Returns:
        Dictionary of results
    """
    print(f"\n{'='*70}")
    print(f"Analyzing: {network_name}")
    print(f"{'='*70}")
    
    # Detect communities
    print(f"  • Detecting communities...")
    communities = detect_communities_louvain(G)
    n_communities = len(set(communities.values()))
    print(f"    Found {n_communities} communities")
    
    # Extract major labels
    print(f"  • Extracting major labels...")
    majors = extract_attribute_labels(G, 'major')
    n_majors = len(set(majors.values()))
    print(f"    Found {n_majors} distinct majors")
    print(f"    Nodes with major info: {len(majors)}/{G.number_of_nodes()}")
    
    if len(majors) < 10:
        print(f"  ⚠ Warning: Too few nodes with major information")
        return None
    
    # Calculate NMI
    print(f"  • Calculating alignment metrics...")
    nmi = calculate_nmi(communities, majors)
    print(f"    NMI (Communities vs Majors): {nmi:.4f}")
    
    # Analyze community purity
    df_alignment = analyze_community_attribute_alignment(communities, majors)
    avg_purity = df_alignment['purity'].mean()
    print(f"    Average Community Purity: {avg_purity:.4f}")
    
    # Visualize
    visualize_community_structure(G, communities, majors, network_name, results_dir)
    
    # Save alignment details
    csv_path = results_dir / f'{network_name}_community_alignment.csv'
    df_alignment.to_csv(csv_path, index=False)
    
    return {
        'network': network_name,
        'n_nodes': G.number_of_nodes(),
        'n_edges': G.number_of_edges(),
        'n_communities': n_communities,
        'n_majors': n_majors,
        'nmi': nmi,
        'avg_purity': avg_purity
    }


def main():
    """Main analysis function"""
    print("=" * 70)
    print("Question 6: Community Detection and Research Question Validation")
    print("=" * 70)
    
    print(f"\nResearch Question:")
    print(f"{RESEARCH_QUESTION}")
    print(f"\nHypothesis:")
    print(f"{HYPOTHESIS}")
    
    # Set random seed
    np.random.seed(42)
    
    # Initialize loader
    loader = Facebook100Loader()
    
    # Get available networks
    available = loader.get_available_networks()
    
    if not available:
        print("\n⚠ ERROR: No .mat files found in data/ directory!")
        return
    
    # Select diverse universities (if available, otherwise use what we have)
    target_universities = ['Caltech36', 'MIT8', 'Stanford3', 'Duke14', 'Yale4']
    universities_to_analyze = [uni for uni in target_universities if uni in available]
    
    if not universities_to_analyze:
        # Use first 3 available
        universities_to_analyze = available[:min(3, len(available))]
    
    print(f"\nSelected universities for analysis: {universities_to_analyze}")
    
    # Create results directory
    results_dir = PlotUtils.ensure_results_dir('q6')
    
    # Analyze each network
    all_results = []
    
    for uni_name in universities_to_analyze:
        result = loader.load_network(uni_name)
        if result is not None:
            G, attrs = result
            analysis_result = analyze_network(uni_name, G, results_dir)
            if analysis_result:
                all_results.append(analysis_result)
    
    if not all_results:
        print("\n⚠ ERROR: Could not analyze any networks!")
        return
    
    # Create summary
    df_results = pd.DataFrame(all_results)
    csv_path = results_dir / 'community_detection_summary.csv'
    df_results.to_csv(csv_path, index=False)
    print(f"\n✓ Saved summary to: {csv_path}")
    
    # Print overall summary
    print("\n" + "=" * 70)
    print("Overall Summary")
    print("=" * 70)
    
    print(f"\nAverage NMI: {df_results['nmi'].mean():.4f}")
    print(f"Average Community Purity: {df_results['avg_purity'].mean():.4f}")
    
    print(f"\n{'Network':<20} {'NMI':>8} {'Purity':>8} {'Communities':>12} {'Majors':>8}")
    print("-" * 70)
    for _, row in df_results.iterrows():
        print(f"{row['network']:<20} {row['nmi']:>8.4f} {row['avg_purity']:>8.4f} "
              f"{row['n_communities']:>12} {row['n_majors']:>8}")
    
    # Conclusion
    print("\n" + "=" * 70)
    print("CONCLUSION")
    print("=" * 70)
    
    avg_nmi = df_results['nmi'].mean()
    
    if avg_nmi > 0.3:
        conclusion = "HYPOTHESIS CONFIRMED"
        explanation = (
            f"The average NMI of {avg_nmi:.4f} indicates significant alignment "
            "between detected communities and student majors. This supports "
            "homophily-based group formation in university social networks."
        )
    elif avg_nmi > 0.15:
        conclusion = "HYPOTHESIS PARTIALLY CONFIRMED"
        explanation = (
            f"The average NMI of {avg_nmi:.4f} shows moderate alignment "
            "between communities and majors, suggesting homophily plays a role "
            "but other factors also influence network structure."
        )
    else:
        conclusion = "HYPOTHESIS NOT STRONGLY SUPPORTED"
        explanation = (
            f"The average NMI of {avg_nmi:.4f} indicates weak alignment, "
            "suggesting that while major-based homophily may exist, other "
            "social processes dominate community formation."
        )
    
    print(f"\n{conclusion}")
    print(f"\n{explanation}")
    
    print("\n✓ Community detection analysis complete!")


if __name__ == "__main__":
    main()
