"""
Question 5: Label Propagation
Implement label propagation algorithm to recover missing vertex attributes
"""

import sys
from pathlib import Path
import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Set
import random
from collections import Counter

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from data_loader import Facebook100Loader
from utils import PlotUtils


class LabelPropagation:
    """Label Propagation algorithm for attribute recovery"""
    
    def __init__(self, G: nx.Graph, attribute_name: str):
        """
        Initialize label propagation
        
        Args:
            G: NetworkX graph with node attributes
            attribute_name: Name of the attribute to recover
        """
        self.G = G
        self.attribute_name = attribute_name
        self.known_labels = {}
        self.unknown_nodes = set()
        self.true_labels = {}
    
    def simulate_missing_data(self, fraction: float) -> Dict[int, any]:
        """
        Simulate missing data by removing attribute values from nodes
        
        Args:
            fraction: Fraction of nodes to make unknown (0.0 to 1.0)
            
        Returns:
            Dictionary of known labels (node -> label)
        """
        all_nodes = list(self.G.nodes())
        
        # Extract true labels
        self.true_labels = {}
        for node in all_nodes:
            if self.attribute_name in self.G.nodes[node]:
                label = self.G.nodes[node][self.attribute_name]
                # Skip missing values (0 or NaN)
                if label not in [0, np.nan] and not pd.isna(label):
                    self.true_labels[node] = label
        
        # Select nodes to keep as known
        nodes_with_labels = list(self.true_labels.keys())
        n_known = int(len(nodes_with_labels) * (1 - fraction))
        
        known_nodes = random.sample(nodes_with_labels, n_known)
        
        # Create known and unknown sets
        self.known_labels = {node: self.true_labels[node] for node in known_nodes}
        self.unknown_nodes = set(nodes_with_labels) - set(known_nodes)
        
        return self.known_labels
    
    def propagate(self, max_iterations: int = 100, convergence_threshold: float = 0.01) -> Dict[int, any]:
        """
        Run label propagation algorithm
        
        Args:
            max_iterations: Maximum number of iterations
            convergence_threshold: Convergence threshold (fraction of changed labels)
            
        Returns:
            Dictionary of predicted labels for all nodes
        """
        # Initialize predictions with known labels
        predictions = self.known_labels.copy()
        
        # Iteratively update unknown nodes
        for iteration in range(max_iterations):
            changed = 0
            new_predictions = predictions.copy()
            
            # Update each unknown node
            for node in self.unknown_nodes:
                # Get neighbor labels
                neighbor_labels = []
                for neighbor in self.G.neighbors(node):
                    if neighbor in predictions:
                        neighbor_labels.append(predictions[neighbor])
                
                if neighbor_labels:
                    # Majority vote
                    label_counts = Counter(neighbor_labels)
                    most_common_label = label_counts.most_common(1)[0][0]
                    
                    # Check if prediction changed
                    if node not in new_predictions or new_predictions[node] != most_common_label:
                        changed += 1
                    
                    new_predictions[node] = most_common_label
            
            predictions = new_predictions
            
            # Check convergence
            if len(self.unknown_nodes) > 0:
                change_fraction = changed / len(self.unknown_nodes)
                if change_fraction < convergence_threshold:
                    print(f"    Converged at iteration {iteration+1}")
                    break
        
        return predictions
    
    def evaluate(self, predictions: Dict[int, any]) -> Dict[str, float]:
        """
        Evaluate prediction accuracy
        
        Args:
            predictions: Dictionary of predicted labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        if not self.unknown_nodes:
            return {'accuracy': 0.0, 'mae': 0.0, 'n_predicted': 0}
        
        # Calculate accuracy for categorical attributes
        correct = 0
        total = 0
        absolute_errors = []
        
        for node in self.unknown_nodes:
            if node in predictions:
                predicted = predictions[node]
                true_label = self.true_labels[node]
                
                if predicted == true_label:
                    correct += 1
                
                # Calculate absolute error (for numeric attributes like year)
                try:
                    abs_error = abs(float(predicted) - float(true_label))
                    absolute_errors.append(abs_error)
                except:
                    pass
                
                total += 1
        
        accuracy = correct / total if total > 0 else 0.0
        mae = np.mean(absolute_errors) if absolute_errors else 0.0
        
        return {
            'accuracy': accuracy,
            'mae': mae,
            'n_predicted': total,
            'n_correct': correct
        }


def run_experiment(G: nx.Graph, network_name: str, attribute_name: str,
                   attribute_label: str, results_dir: Path) -> pd.DataFrame:
    """
    Run label propagation experiment for an attribute

    Args:
        G: NetworkX graph
        network_name: Name of the network
        attribute_name: Attribute to recover
        attribute_label: Human-readable attribute label
        results_dir: Directory to save results

    Returns:
        DataFrame with results
    """
    print(f"\n  Attribute: {attribute_label}")
    print(f"  {'-'*60}")

    # Fractions to test (from PDF Table 1: 0.1, 0.2, 0.3, 0.4)
    fractions = [0.10, 0.20, 0.30, 0.40]
    all_results = []
    
    for fraction in fractions:
        print(f"  • Missing data: {fraction*100:.0f}%")
        
        # Initialize label propagation
        lp = LabelPropagation(G, attribute_name)
        
        # Simulate missing data
        known_labels = lp.simulate_missing_data(fraction)
        print(f"    Known nodes: {len(known_labels)}")
        print(f"    Unknown nodes: {len(lp.unknown_nodes)}")
        
        # Propagate labels
        predictions = lp.propagate(max_iterations=100)
        
        # Evaluate
        metrics = lp.evaluate(predictions)
        
        print(f"    Accuracy: {metrics['accuracy']:.4f}")
        print(f"    MAE: {metrics['mae']:.4f}")
        
        all_results.append({
            'network': network_name,
            'attribute': attribute_label,
            'missing_fraction': fraction,
            'accuracy': metrics['accuracy'],
            'mae': metrics['mae'],
            'n_predicted': metrics['n_predicted'],
            'n_correct': metrics['n_correct']
        })
    
    return pd.DataFrame(all_results)


def plot_results(df_results: pd.DataFrame, network_name: str, results_dir: Path):
    """
    Plot label propagation results
    
    Args:
        df_results: DataFrame with results
        network_name: Name of the network
        results_dir: Directory to save plots
    """
    print(f"\n  Creating visualizations...")
    
    attributes = df_results['attribute'].unique()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot accuracy
    for attr in attributes:
        df_attr = df_results[df_results['attribute'] == attr]
        ax1.plot(df_attr['missing_fraction'] * 100, df_attr['accuracy'], 
                marker='o', label=attr, linewidth=2, markersize=8)
    
    ax1.set_xlabel('Missing Data (%)', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title(f'{network_name}: Label Propagation Accuracy', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])
    
    # Plot MAE (only for numeric attributes)
    df_with_mae = df_results[df_results['mae'] > 0]
    if not df_with_mae.empty:
        for attr in df_with_mae['attribute'].unique():
            df_attr = df_with_mae[df_with_mae['attribute'] == attr]
            ax2.plot(df_attr['missing_fraction'] * 100, df_attr['mae'], 
                    marker='s', label=attr, linewidth=2, markersize=8)
        
        ax2.set_xlabel('Missing Data (%)', fontsize=12)
        ax2.set_ylabel('Mean Absolute Error (MAE)', fontsize=12)
        ax2.set_title(f'{network_name}: Label Propagation MAE', fontsize=13, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, 'No numeric attributes', 
                ha='center', va='center', transform=ax2.transAxes, fontsize=12)
    
    plt.tight_layout()
    save_path = results_dir / f'{network_name}_label_propagation_results.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"    Saved: {save_path}")
    plt.close()


def main():
    """Main analysis function"""
    print("=" * 70)
    print("Question 5: Label Propagation")
    print("=" * 70)
    print("\nPDF Requirement: Evaluate on >10 graphs")
    print("PDF Requirement: Recover dorm, major, and gender attributes\n")
    
    # Set random seed
    random.seed(42)
    np.random.seed(42)
    
    # Initialize loader
    loader = Facebook100Loader()
    
    # Get available networks
    available = loader.get_available_networks()
    
    if not available:
        print("\n⚠ ERROR: No networks available!")
        return
    
    # Select multiple networks (>10 as per PDF)
    target_count = min(15, len(available))  # Use 15 networks if available
    selected_networks = available[:target_count]
    
    print(f"Selected {len(selected_networks)} networks for analysis")
    print(f"Networks: {', '.join(selected_networks[:5])}..." if len(selected_networks) > 5 else f"Networks: {', '.join(selected_networks)}")
    
    # Create results directory
    results_dir = PlotUtils.ensure_results_dir('q5')
    
    # Attributes to recover (from PDF Table 1: dorm, major, gender, year)
    attributes_to_test = {
        'dorm': 'Dorm',
        'major': 'Major',
        'gender': 'Gender',
        'year': 'Year'
    }
    
    # Run experiments on all selected networks
    all_network_results = []
    
    for network_name in selected_networks:
        print(f"\n{'='*70}")
        print(f"NETWORK: {network_name}")
        print(f"{'='*70}")
        
        result = loader.load_network(network_name)
        
        if result is None:
            print(f"✗ Failed to load {network_name}, skipping...")
            continue
        
        G, attrs = result
        print(f"✓ Loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        
        # Skip very large networks for efficiency
        if G.number_of_nodes() > 10000:
            print(f"⚠ Skipping {network_name} (too large: {G.number_of_nodes()} nodes)")
            continue
        
        # Run experiments for each attribute
        print(f"\nRunning Label Propagation Experiments")
        print("-" * 70)
        
        network_results = []
        
        for attr_name, attr_label in attributes_to_test.items():
            try:
                df_attr = run_experiment(G, network_name, attr_name, attr_label, results_dir)
                network_results.append(df_attr)
            except Exception as e:
                print(f"  ✗ Error with {attr_label}: {e}")
                continue
        
        if network_results:
            # Combine results for this network
            df_network = pd.concat(network_results, ignore_index=True)
            all_network_results.append(df_network)
            
            # Plot results for this network
            plot_results(df_network, network_name, results_dir)
    
    if not all_network_results:
        print("\n⚠ ERROR: No successful experiments!")
        return
    
    # Combine all results
    df_all = pd.concat(all_network_results, ignore_index=True)
    
    # Save combined results
    csv_path = results_dir / 'all_networks_label_propagation_results.csv'
    df_all.to_csv(csv_path, index=False)
    print(f"\n✓ Saved combined results to: {csv_path}")
    
    # Print summary
    print("\n" + "=" * 70)
    print("Overall Summary (All Networks)")
    print("=" * 70)

    for attr in attributes_to_test.values():
        df_attr = df_all[df_all['attribute'] == attr]
        if not df_attr.empty:
            print(f"\n{attr}:")
            print(f"  Average Accuracy: {df_attr['accuracy'].mean():.4f}")
            print(f"  Std Dev: {df_attr['accuracy'].std():.4f}")
            if df_attr['mae'].mean() > 0:
                print(f"  Average MAE: {df_attr['mae'].mean():.4f}")
            print(f"  Networks analyzed: {df_attr['network'].nunique()}")

    # Print Table 1 style summary (per PDF specification)
    print("\n" + "=" * 70)
    print("Table 1 Style Summary (Average Accuracy across all networks)")
    print("=" * 70)
    print(f"\n{'':20} {'fraction removed':^40}")
    print(f"{'':20} {'0.1':>10} {'0.2':>10} {'0.3':>10} {'0.4':>10}")
    print("-" * 60)

    for attr_key, attr_label in attributes_to_test.items():
        df_attr = df_all[df_all['attribute'] == attr_label]
        if not df_attr.empty:
            row = f"{attr_label:<20}"
            for frac in [0.1, 0.2, 0.3, 0.4]:
                df_frac = df_attr[df_attr['missing_fraction'] == frac]
                if not df_frac.empty:
                    avg_acc = df_frac['accuracy'].mean()
                    row += f" {avg_acc:>9.3f}"
                else:
                    row += f" {'N/A':>9}"
            print(row)

    print("\n✓ Label propagation experiment complete!")


if __name__ == "__main__":
    main()
