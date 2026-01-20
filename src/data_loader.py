"""
Data loader module for Facebook100 dataset
Handles loading .mat files and converting to NetworkX graphs
"""

import os
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np
import networkx as nx

try:
    from scipy.io import loadmat
except ImportError:
    print("Warning: scipy not installed. Install with: pip install scipy")
    loadmat = None


class Facebook100Loader:
    """Loader for Facebook100 dataset .mat files"""
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize the loader
        
        Args:
            data_dir: Directory containing .mat files
        """
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)
            print(f"Created data directory: {self.data_dir}")
    
    def load_mat_file(self, filename: str) -> Optional[Dict]:
        """
        Load a .mat file
        
        Args:
            filename: Name of the .mat file (with or without .mat extension)
            
        Returns:
            Dictionary containing the loaded data, or None if failed
        """
        if loadmat is None:
            raise ImportError("scipy is required to load .mat files. Install with: pip install scipy")
        
        # Add .mat extension if not present
        if not filename.endswith('.mat'):
            filename = f"{filename}.mat"
        
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            print(f"Error: File not found: {filepath}")
            print(f"Please download the dataset and place .mat files in {self.data_dir}/")
            return None
        
        try:
            data = loadmat(str(filepath))
            return data
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None
    
    def load_network(self, university_name: str) -> Optional[Tuple[nx.Graph, np.ndarray]]:
        """
        Load a university network and convert to NetworkX graph
        
        Args:
            university_name: Name of the university (e.g., 'Caltech36', 'MIT8')
            
        Returns:
            Tuple of (graph, attributes) where:
            - graph: NetworkX Graph object
            - attributes: numpy array of node attributes (n_nodes x n_attributes)
            Returns None if loading fails
        """
        data = self.load_mat_file(university_name)
        
        if data is None:
            return None
        
        # Extract adjacency matrix
        # The .mat file should contain a sparse adjacency matrix
        if 'A' in data:
            adj_matrix = data['A']
        elif 'network' in data:
            adj_matrix = data['network']
        else:
            # Try to find the adjacency matrix
            possible_keys = [k for k in data.keys() if not k.startswith('__')]
            print(f"Available keys: {possible_keys}")
            if possible_keys:
                adj_matrix = data[possible_keys[0]]
            else:
                print("Error: Could not find adjacency matrix in .mat file")
                return None
        
        # Create NetworkX graph from adjacency matrix
        try:
            G = nx.from_scipy_sparse_array(adj_matrix)
        except Exception as e:
            print(f"Error creating graph from {university_name}: {e}")
            return None

        # Extract node attributes if available
        attributes = None
        if 'local_info' in data:
            attributes = data['local_info']
        elif len(possible_keys) > 1:
            attributes = data[possible_keys[1]]

        # Add attributes to nodes if available
        if attributes is not None:
            self._add_attributes_to_graph(G, attributes)

        return G, attributes
    
    def _add_attributes_to_graph(self, G: nx.Graph, attributes: np.ndarray):
        """
        Add node attributes to the graph

        Attribute columns (based on Facebook100 dataset specification):
        0: status (1=student, 2=faculty, etc. - undergraduate, graduate, faculty, staff, alumni)
        1: gender (1=male, 2=female, 0=missing)
        2: major
        3: second major/minor
        4: dorm/house
        5: year (graduation year)
        6: high school (if available)
        """
        attribute_names = [
            'status',
            'gender',
            'major',
            'second_major',
            'dorm',
            'year',
            'high_school'
        ]
        
        n_nodes = G.number_of_nodes()
        n_attrs = min(attributes.shape[1], len(attribute_names))
        
        for node_id in range(n_nodes):
            node_attrs = {}
            for i in range(n_attrs):
                value = attributes[node_id, i]
                # Convert to int if it's a whole number, otherwise keep as float
                if isinstance(value, (np.integer, np.floating)):
                    value = int(value) if value == int(value) else float(value)
                node_attrs[attribute_names[i]] = value
            
            G.nodes[node_id].update(node_attrs)
    
    def get_available_networks(self) -> list:
        """
        Get list of available .mat files in the data directory

        Returns:
            List of network names (without .mat extension)
        """
        # Files to skip (not actual network files)
        skip_files = {'schools', 'school_info', 'metadata'}

        mat_files = list(self.data_dir.glob("*.mat"))
        return [f.stem for f in mat_files if f.stem not in skip_files]
    
    def load_multiple_networks(self, university_names: list) -> Dict[str, Tuple[nx.Graph, np.ndarray]]:
        """
        Load multiple university networks
        
        Args:
            university_names: List of university names
            
        Returns:
            Dictionary mapping university names to (graph, attributes) tuples
        """
        networks = {}
        for uni_name in university_names:
            print(f"Loading {uni_name}...")
            result = self.load_network(uni_name)
            if result is not None:
                networks[uni_name] = result
                G, attrs = result
                print(f"  ✓ Loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
            else:
                print(f"  ✗ Failed to load {uni_name}")
        
        return networks


def test_loader():
    """Test the data loader with available datasets"""
    print("=" * 60)
    print("Testing Facebook100 Data Loader")
    print("=" * 60)
    
    loader = Facebook100Loader()
    
    # Check for available networks
    available = loader.get_available_networks()
    print(f"\nAvailable networks in data/: {available}")
    
    if not available:
        print("\n⚠ No .mat files found in data/ directory")
        print("Please download the dataset first. See DATA_DOWNLOAD.md for instructions.")
        return
    
    # Try to load the first available network
    test_network = available[0]
    print(f"\nTesting with: {test_network}")
    result = loader.load_network(test_network)
    
    if result:
        G, attrs = result
        print(f"\n✓ Successfully loaded {test_network}")
        print(f"  Nodes: {G.number_of_nodes()}")
        print(f"  Edges: {G.number_of_edges()}")
        print(f"  Attributes shape: {attrs.shape if attrs is not None else 'N/A'}")
        
        # Print sample node attributes
        if G.number_of_nodes() > 0:
            sample_node = list(G.nodes())[0]
            print(f"\n  Sample node ({sample_node}) attributes:")
            for key, value in G.nodes[sample_node].items():
                print(f"    {key}: {value}")
    else:
        print(f"\n✗ Failed to load {test_network}")


if __name__ == "__main__":
    test_loader()
