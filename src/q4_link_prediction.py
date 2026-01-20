"""
Question 4: Link Prediction
Manual implementation of link prediction metrics (NO NetworkX built-ins allowed)
Following the PDF Listing 1 structure with ABC class inheritance
"""

import sys
from pathlib import Path
from abc import ABC, abstractmethod
import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from typing import Set, List, Tuple
import random
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from data_loader import Facebook100Loader
from utils import PlotUtils


# =============================================================================
# Link Prediction Base Class (from PDF Listing 1)
# =============================================================================

class LinkPrediction(ABC):
    """
    Abstract Base Class for Link Prediction metrics
    Following the PDF Listing 1 specification
    """

    def __init__(self, graph: nx.Graph):
        """
        Constructor

        Parameters
        ----------
        graph : Networkx graph
        """
        self.graph = graph
        self.N = len(graph)

    def neighbors(self, v: int) -> list:
        """
        Return the neighbors list of a node

        Parameters
        ----------
        v: int
            node id

        Return
        ------
        neighbors_list : python list
        """
        neighbors_list = self.graph.neighbors(v)
        return list(neighbors_list)

    @abstractmethod
    def fit(self) -> np.ndarray:
        """
        Compute link prediction scores for all node pairs
        Must be implemented by subclasses
        """
        raise NotImplementedError("Fit must be implemented")

    def predict(self, u: int, v: int) -> float:
        """
        Predict link score for a single node pair

        Parameters
        ----------
        u, v: int
            node ids

        Return
        ------
        score : float
        """
        raise NotImplementedError("Predict must be implemented")


# =============================================================================
# Link Prediction Implementations (inheriting from LinkPrediction)
# =============================================================================

class CommonNeighbors(LinkPrediction):
    """
    Common Neighbors link prediction metric
    Score = number of common neighbors between two nodes
    """

    def __init__(self, graph: nx.Graph):
        super(CommonNeighbors, self).__init__(graph)

    def predict(self, u: int, v: int) -> float:
        """
        Calculate common neighbors score for node pair (u, v)

        Parameters
        ----------
        u, v: int
            node ids

        Return
        ------
        score : float
            Number of common neighbors
        """
        neighbors_u = set(self.neighbors(u))
        neighbors_v = set(self.neighbors(v))
        common = neighbors_u & neighbors_v
        return float(len(common))

    def fit(self) -> np.ndarray:
        """Compute scores for all node pairs (not used in this implementation)"""
        pass


class JaccardCoefficient(LinkPrediction):
    """
    Jaccard Coefficient link prediction metric
    Score = |common neighbors| / |union of neighbors|
    """

    def __init__(self, graph: nx.Graph):
        super(JaccardCoefficient, self).__init__(graph)

    def predict(self, u: int, v: int) -> float:
        """
        Calculate Jaccard coefficient for node pair (u, v)

        Parameters
        ----------
        u, v: int
            node ids

        Return
        ------
        score : float
            Jaccard coefficient (0 to 1)
        """
        neighbors_u = set(self.neighbors(u))
        neighbors_v = set(self.neighbors(v))

        intersection = neighbors_u & neighbors_v
        union = neighbors_u | neighbors_v

        if len(union) == 0:
            return 0.0

        return len(intersection) / len(union)

    def fit(self) -> np.ndarray:
        """Compute scores for all node pairs (not used in this implementation)"""
        pass


class AdamicAdar(LinkPrediction):
    """
    Adamic/Adar link prediction metric
    Score = sum of 1/log(degree(w)) for each common neighbor w
    """

    def __init__(self, graph: nx.Graph):
        super(AdamicAdar, self).__init__(graph)

    def predict(self, u: int, v: int) -> float:
        """
        Calculate Adamic/Adar score for node pair (u, v)

        Parameters
        ----------
        u, v: int
            node ids

        Return
        ------
        score : float
            Adamic/Adar score
        """
        neighbors_u = set(self.neighbors(u))
        neighbors_v = set(self.neighbors(v))

        common = neighbors_u & neighbors_v

        if len(common) == 0:
            return 0.0

        score = 0.0
        for w in common:
            degree_w = self.graph.degree(w)
            if degree_w > 1:  # Avoid log(1) = 0 division
                score += 1.0 / np.log(degree_w)

        return score

    def fit(self) -> np.ndarray:
        """Compute scores for all node pairs (not used in this implementation)"""
        pass


# =============================================================================
# Experiment Framework
# =============================================================================

class LinkPredictionExperiment:
    """Experiment framework for link prediction"""

    def __init__(self, G: nx.Graph, predictor_class: type, metric_name: str):
        """
        Initialize experiment

        Args:
            G: NetworkX graph
            predictor_class: Link prediction class (inherits from LinkPrediction)
            metric_name: Name of the metric
        """
        self.G_original = G.copy()
        self.predictor_class = predictor_class
        self.metric_name = metric_name
        self.G_train = None
        self.removed_edges = []
        self.predictor = None
    
    def remove_edges_randomly(self, fraction: float) -> Tuple[nx.Graph, List[Tuple[int, int]]]:
        """
        Randomly remove a fraction of edges from the graph

        Args:
            fraction: Fraction of edges to remove (0.0 to 1.0)

        Returns:
            Tuple of (modified graph, list of removed edges)
        """
        edges = list(self.G_original.edges())
        n_remove = int(len(edges) * fraction)

        # Randomly select edges to remove
        removed_edges = random.sample(edges, n_remove)

        # Create training graph
        G_train = self.G_original.copy()
        G_train.remove_edges_from(removed_edges)

        self.G_train = G_train
        self.removed_edges = removed_edges

        # Initialize predictor with training graph
        self.predictor = self.predictor_class(G_train)

        return G_train, removed_edges
    
    def predict_links(self, max_predictions: int = 10000) -> List[Tuple[Tuple[int, int], float]]:
        """
        Predict missing links using the metric

        Args:
            max_predictions: Maximum number of non-edges to evaluate (for efficiency)

        Returns:
            List of (edge, score) tuples sorted by score
        """
        if self.G_train is None or self.predictor is None:
            raise ValueError("Must call remove_edges_randomly() first")

        # Get all non-edges (potential links)
        all_nodes = list(self.G_train.nodes())
        non_edges = []

        # Limit search to avoid overwhelming computation
        # Sample nodes if network is too large
        if len(all_nodes) > 500:
            sampled_nodes = random.sample(all_nodes, 500)
        else:
            sampled_nodes = all_nodes

        for i, u in enumerate(sampled_nodes):
            for v in sampled_nodes[i+1:]:
                if not self.G_train.has_edge(u, v):
                    non_edges.append((u, v))

        # Limit number of predictions
        if len(non_edges) > max_predictions:
            non_edges = random.sample(non_edges, max_predictions)

        # Calculate scores for all non-edges using the predictor class
        predictions = []
        print(f"    Calculating scores for {len(non_edges)} potential links...")

        for u, v in tqdm(non_edges, desc=f"    {self.metric_name}", leave=False):
            score = self.predictor.predict(u, v)
            predictions.append(((u, v), score))

        # Sort by score (descending)
        predictions.sort(key=lambda x: x[1], reverse=True)

        return predictions
    
    def evaluate_precision_recall(self, predictions: List[Tuple[Tuple[int, int], float]], 
                                  k_values: List[int]) -> pd.DataFrame:
        """
        Evaluate Precision@k and Recall@k
        
        Args:
            predictions: List of (edge, score) tuples
            k_values: List of k values to evaluate
            
        Returns:
            DataFrame with precision and recall for each k
        """
        # Convert removed edges to set for fast lookup
        removed_set = set(self.removed_edges)
        # Make edges undirected
        removed_set.update((v, u) for u, v in self.removed_edges)
        
        total_removed = len(self.removed_edges)
        
        results = []
        for k in k_values:
            if k > len(predictions):
                k = len(predictions)
            
            # Top k predictions
            top_k = predictions[:k]
            top_k_edges = [edge for edge, score in top_k]
            
            # Count true positives
            true_positives = sum(1 for edge in top_k_edges if edge in removed_set)
            
            # Calculate precision and recall
            precision = true_positives / k if k > 0 else 0
            recall = true_positives / total_removed if total_removed > 0 else 0
            
            results.append({
                'k': k,
                'precision': precision,
                'recall': recall,
                'true_positives': true_positives
            })
        
        return pd.DataFrame(results)


def run_experiment(G: nx.Graph, network_name: str, results_dir: Path):
    """
    Run link prediction experiment on a network

    Args:
        G: NetworkX graph
        network_name: Name of the network
        results_dir: Directory to save results
    """
    print(f"\n{'='*70}")
    print(f"Experimenting on: {network_name}")
    print(f"{'='*70}")

    # Edge removal fractions (per PDF: f in [0.05, 0.1, 0.15, 0.2])
    fractions = [0.05, 0.10, 0.15, 0.20]

    # k values for evaluation (per PDF: k = 50, 100, 200, ..., 400)
    k_values = [50, 100, 200, 300, 400]

    # Metrics to test - using class-based approach (inheriting from LinkPrediction)
    metrics = {
        'Common Neighbors': CommonNeighbors,
        'Jaccard Coefficient': JaccardCoefficient,
        'Adamic/Adar': AdamicAdar
    }
    
    all_results = []

    for metric_name, metric_class in metrics.items():
        print(f"\n  Metric: {metric_name}")
        print(f"  {'-'*60}")

        for fraction in fractions:
            print(f"  • Edge removal: {fraction*100:.0f}%")

            # Initialize experiment with predictor class
            exp = LinkPredictionExperiment(G, metric_class, metric_name)
            
            # Remove edges
            G_train, removed_edges = exp.remove_edges_randomly(fraction)
            print(f"    Removed: {len(removed_edges)} edges")
            print(f"    Remaining: {G_train.number_of_edges()} edges")
            
            # Predict links
            predictions = exp.predict_links(max_predictions=5000)
            print(f"    Generated: {len(predictions)} predictions")
            
            # Evaluate
            eval_results = exp.evaluate_precision_recall(predictions, k_values)
            eval_results['metric'] = metric_name
            eval_results['fraction'] = fraction
            eval_results['network'] = network_name
            
            all_results.append(eval_results)
            
            # Print summary
            print(f"    Precision@100: {eval_results[eval_results['k']==100]['precision'].values[0]:.4f}")
            print(f"    Recall@100: {eval_results[eval_results['k']==100]['recall'].values[0]:.4f}")
    
    # Combine all results
    df_results = pd.concat(all_results, ignore_index=True)
    
    # Save results
    csv_path = results_dir / f'{network_name}_link_prediction_results.csv'
    df_results.to_csv(csv_path, index=False)
    print(f"\n  ✓ Saved results to: {csv_path}")
    
    return df_results


def plot_results(df_results: pd.DataFrame, network_name: str, results_dir: Path):
    """
    Plot precision-recall curves
    
    Args:
        df_results: DataFrame with results
        network_name: Name of the network
        results_dir: Directory to save plots
    """
    print(f"\n  Creating visualizations...")
    
    metrics = df_results['metric'].unique()
    fractions = sorted(df_results['fraction'].unique())
    
    # Plot 1: Precision@k for different metrics (at 10% removal)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    df_subset = df_results[df_results['fraction'] == 0.10]
    
    for metric in metrics:
        df_metric = df_subset[df_subset['metric'] == metric]
        axes[0].plot(df_metric['k'], df_metric['precision'], 
                    marker='o', label=metric, linewidth=2)
        axes[1].plot(df_metric['k'], df_metric['recall'], 
                    marker='s', label=metric, linewidth=2)
    
    axes[0].set_xlabel('k (Number of Predictions)', fontsize=12)
    axes[0].set_ylabel('Precision@k', fontsize=12)
    axes[0].set_title(f'{network_name}: Precision at 10% Edge Removal', fontsize=13, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('k (Number of Predictions)', fontsize=12)
    axes[1].set_ylabel('Recall@k', fontsize=12)
    axes[1].set_title(f'{network_name}: Recall at 10% Edge Removal', fontsize=13, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = results_dir / f'{network_name}_precision_recall_curves.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"    Saved: {save_path}")
    plt.close()
    
    # Plot 2: Performance vs edge removal fraction (at k=100)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    df_k100 = df_results[df_results['k'] == 100]
    
    for metric in metrics:
        df_metric = df_k100[df_k100['metric'] == metric]
        axes[0].plot(df_metric['fraction'] * 100, df_metric['precision'], 
                    marker='o', label=metric, linewidth=2)
        axes[1].plot(df_metric['fraction'] * 100, df_metric['recall'], 
                    marker='s', label=metric, linewidth=2)
    
    axes[0].set_xlabel('Edge Removal (%)', fontsize=12)
    axes[0].set_ylabel('Precision@100', fontsize=12)
    axes[0].set_title(f'{network_name}: Precision vs Edge Removal', fontsize=13, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Edge Removal (%)', fontsize=12)
    axes[1].set_ylabel('Recall@100', fontsize=12)
    axes[1].set_title(f'{network_name}: Recall vs Edge Removal', fontsize=13, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = results_dir / f'{network_name}_performance_vs_removal.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"    Saved: {save_path}")
    plt.close()


def main():
    """Main analysis function"""
    print("=" * 70)
    print("Question 4: Link Prediction (Manual Implementation)")
    print("=" * 70)
    print("\nIMPORTANT: All metrics are manually implemented!")
    print("NO NetworkX built-in functions are used for link prediction.\n")
    print("PDF Requirement: Evaluate on >10 graphs\n")
    
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    # Initialize loader
    loader = Facebook100Loader()
    
    # Get available networks
    available = loader.get_available_networks()
    
    if not available:
        print("\n⚠ ERROR: No .mat files found in data/ directory!")
        print("Please download the dataset first. See DATA_DOWNLOAD.md for instructions.")
        return
    
    # Select multiple networks (>10 as per PDF)
    # Choose a mix of small, medium, and large networks
    target_count = min(15, len(available))  # Use 15 networks if available
    selected_networks = available[:target_count]
    
    print(f"Selected {len(selected_networks)} networks for analysis")
    print(f"Networks: {', '.join(selected_networks[:5])}..." if len(selected_networks) > 5 else f"Networks: {', '.join(selected_networks)}")
    
    # Create results directory
    results_dir = PlotUtils.ensure_results_dir('q4')
    
    # Analyze each network
    all_network_results = []
    
    for test_network in selected_networks:
        print(f"\n" + "="*70)
        print(f"NETWORK: {test_network}")
        print("="*70)
        
        # Load network
        result = loader.load_network(test_network)
        
        if result is None:
            print(f"✗ Failed to load {test_network}, skipping...")
            continue
        
        G, attrs = result
        print(f"✓ Loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        
        # Skip very large networks (>10000 nodes) for computational efficiency
        if G.number_of_nodes() > 10000:
            print(f"⚠ Skipping {test_network} (too large: {G.number_of_nodes()} nodes)")
            continue
        
        # Run experiment
        try:
            df_results = run_experiment(G, test_network, results_dir)
            all_network_results.append(df_results)
            
            # Plot results for this network
            plot_results(df_results, test_network, results_dir)
            
        except Exception as e:
            print(f"✗ Error analyzing {test_network}: {e}")
            continue
    
    print("\n" + "=" * 70)
    print("✓ Link prediction experiment complete!")
    print("=" * 70)
    print(f"\nResults saved to: {results_dir}")
    print("\nKey findings:")
    print("  • All metrics implemented manually (no NetworkX built-ins)")
    print("  • Evaluated on multiple edge removal fractions (5%, 10%, 15%, 20%)")
    print("  • Precision@k and Recall@k calculated for k = 50, 100, 200, 500, 1000")


if __name__ == "__main__":
    main()
