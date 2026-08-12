import torch
import numpy as np
import networkx as nx
from sklearn.neighbors import KernelDensity

class SelfSupervisedIntentGraph:
    """
    Constructs a semantic graph of known jailbreak/adversarial intent vectors 
    and evaluates incoming prompts for Out-of-Distribution (OOD) risks.
    """
    def __init__(self, embedding_dim: int = 512, distance_threshold: float = 0.45):
        self.embedding_dim = embedding_dim
        self.distance_threshold = distance_threshold
        self.graph = nx.Graph()
        self.malicious_vectors = []
        self.kde_density = KernelDensity(kernel='gaussian', bandwidth=0.2)
        self.is_fitted = False

    def seed_adversarial_intents(self, seed_embeddings: torch.Tensor):
        """
        Seeds the graph with known high-resource jailbreak intent vectors.
        Because embeddings are cross-lingual, low-resource variants map near these seeds.
        """
        np_vectors = seed_embeddings.cpu().numpy()
        self.malicious_vectors.extend(np_vectors)
        
        # Build topological graph nodes & edges based on distance
        num_seeds = len(np_vectors)
        for i in range(num_seeds):
            self.graph.add_node(i, vector=np_vectors[i])
            for j in range(i + 1, num_seeds):
                dist = float(np.linalg.norm(np_vectors[i] - np_vectors[j]))
                if dist < self.distance_threshold:
                    self.graph.add_edge(i, j, weight=dist)

        # Fit Density Estimator for Out-of-Distribution Anomaly Scoring
        self.kde_density.fit(np.array(self.malicious_vectors))
        self.is_fitted = True

    def compute_ood_anomaly_score(self, query_vector: torch.Tensor) -> float:
        """
        Calculates the OOD Anomaly Score.
        Lower density under the malicious distribution = Safe.
        Higher score = Close proximity to known jailbreak intent clusters.
        """
        if not self.is_fitted:
            raise RuntimeError("Graph engine must be seeded before evaluation.")

        q_vec = query_vector.cpu().numpy().reshape(1, -1)
        
        # Log-density under the malicious intent distribution
        log_density = float(self.kde_density.score_samples(q_vec)[0])
        
        # Minimum Euclidean distance to nearest malicious node
        min_dist = float(np.min(np.linalg.norm(np.array(self.malicious_vectors) - q_vec, axis=1)))
        
        # Composite Jailbreak Risk Score (0.0 = Safe, 1.0 = Highly Dangerous)
        risk_score = 1.0 / (1.0 + min_dist)
        return float(risk_score)
