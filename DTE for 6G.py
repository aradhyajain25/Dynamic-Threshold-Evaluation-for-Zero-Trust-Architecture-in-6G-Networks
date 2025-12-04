import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict, deque
import random
from typing import Dict, List, Tuple
import pandas as pd
import math

class ImprovedAttackDetector(nn.Module):
    """Improved Neural Network for UE behavior analysis"""
    def __init__(self, input_dim=10, hidden_dim=128):
        super(ImprovedAttackDetector, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim//2, hidden_dim//4),
            nn.ReLU(),
            nn.Linear(hidden_dim//4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)

class EnhancedCommunity:
    """Enhanced community with realistic trust evaluation"""
    def __init__(self, community_id, asn, controller_capacity=1000):
        self.community_id = community_id
        self.asn = asn
        self.controller_capacity = controller_capacity
        self.static_threshold = 0.75
        self.adaptive_threshold = 0.75
        self.connected_ues = set()
        self.access_logs = deque(maxlen=10000)
        self.trust_history = defaultdict(list)

        # Context factors
        self.current_risk_level = 0.1  # 0-1 scale
        self.network_load = 0.0
        self.recent_attacks = 0

    def update_context(self, num_connected_ues, recent_attack_count, time_of_day):
        """Update community context for adaptive threshold"""
        self.network_load = num_connected_ues / self.controller_capacity
        self.recent_attacks = recent_attack_count
        self.current_risk_level = 0.1 + 0.6 * self.network_load + 0.3 * min(1.0, recent_attack_count / 10)

        # Adjust adaptive threshold based on context
        base_adjustment = 0.2 * self.current_risk_level
        load_adjustment = 0.15 * max(0, self.network_load - 0.7)
        attack_adjustment = 0.1 * min(1.0, recent_attack_count / 5)

        self.adaptive_threshold = 0.65 + base_adjustment + load_adjustment + attack_adjustment
        self.adaptive_threshold = max(0.4, min(0.95, self.adaptive_threshold))

    def evaluate_trust_static(self, behavior_features):
        """Static threshold evaluation - always uses fixed threshold"""
        trust_score = self.calculate_comprehensive_trust(behavior_features)
        return trust_score > self.static_threshold, trust_score

    def evaluate_trust_adaptive(self, ue_id, behavior_features, historical_data):
        """Adaptive threshold evaluation considering context and history"""
        base_trust = self.calculate_comprehensive_trust(behavior_features)

        # Consider historical behavior pattern
        history_weight = 0.0
        if ue_id in historical_data and len(historical_data[ue_id]) > 0:
            recent_trust_scores = [self.calculate_comprehensive_trust(behavior)
                                 for behavior in historical_data[ue_id][-3:]]
            history_trust = np.mean(recent_trust_scores)
            # Only use history if consistent (low variance)
            if np.std(recent_trust_scores) < 0.2:
                history_weight = 0.25
                base_trust = (1 - history_weight) * base_trust + history_weight * history_trust

        # Consider behavior trends
        if len(historical_data.get(ue_id, [])) >= 2:
            recent_trend = base_trust - self.calculate_comprehensive_trust(historical_data[ue_id][-1])
            if recent_trend < -0.3:  # Significant negative trend
                base_trust *= 0.8

        decision = base_trust > self.adaptive_threshold
        return decision, base_trust

    def calculate_comprehensive_trust(self, behavior_features):
        """Calculate trust score using multiple weighted factors"""
        if len(behavior_features) != 10:
            return 0.5

        weights = [0.15, 0.12, 0.13, 0.11, 0.12, 0.10, 0.09, 0.08, 0.06, 0.04]

        # Apply non-linear scoring - penalize bad behaviors more heavily
        scored_features = []
        for i, feature in enumerate(behavior_features):
            if i in [0, 2, 4, 6, 8]:  # Negative indicators (higher is worse)
                score = max(0, 1 - feature * 1.5)  # Heavy penalty for bad behavior
            else:  # Positive indicators (higher is better)
                score = feature
            scored_features.append(max(0, min(1, score)))

        trust_score = sum(w * f for w, f in zip(weights, scored_features))

        # Apply consistency check - penalize erratic behavior
        feature_variance = np.var(behavior_features)
        if feature_variance > 0.3:
            trust_score *= 0.8

        return max(0, min(1, trust_score))

class DynamicUE:
    """UE with evolving behavior patterns"""
    def __init__(self, ue_id, home_community, behavior_type="normal"):
        self.ue_id = ue_id
        self.home_community = home_community
        self.behavior_type = behavior_type
        self.current_community = home_community
        self.behavior_history = []
        self.trust_scores = []
        self.behavior_consistency = random.uniform(0.7, 0.95)
        self.attack_intensity = random.uniform(0.6, 0.9) if behavior_type == "malicious" else 0.0
        self.last_behavior_shift = 0

    def generate_behavior_features(self, time_step, network_conditions):
        """Generate realistic behavior features that evolve over time"""
        base_pattern = self._get_base_behavior_pattern()
        temporal_variation = self._get_temporal_variation(time_step)
        context_factor = self._get_context_factor(network_conditions)

        # Combine factors
        raw_features = []
        for i in range(10):
            base = base_pattern[i]
            temporal = temporal_variation[i]
            context = context_factor

            # Add some randomness with consistency
            noise = random.gauss(0, 0.1) * (1 - self.behavior_consistency)
            feature_value = base + temporal + context + noise

            # Ensure features stay in [0,1] range
            raw_features.append(max(0.0, min(1.0, feature_value)))

        self.behavior_history.append(raw_features)
        return raw_features

    def _get_base_behavior_pattern(self):
        """Get base behavior pattern based on UE type"""
        if self.behavior_type == "normal":
            return [
                random.uniform(0.1, 0.3),   # Low request frequency
                random.uniform(0.8, 1.0),   # High certificate validity
                random.uniform(0.0, 0.2),   # Low failed auth attempts
                random.uniform(0.7, 0.95),  # High protocol compliance
                random.uniform(0.1, 0.4),   # Low unusual access patterns
                random.uniform(0.8, 1.0),   # High software patch level
                random.uniform(0.0, 0.3),   # Low suspicious connections
                random.uniform(0.9, 1.0),   # High geographic consistency
                random.uniform(0.1, 0.3),   # Low traffic anomalies
                random.uniform(0.8, 1.0)    # High behavioral consistency
            ]
        else:  # Malicious
            return [
                random.uniform(0.6, 1.0),   # High request frequency
                random.uniform(0.1, 0.5),   # Low certificate validity
                random.uniform(0.4, 0.9),   # High failed auth attempts
                random.uniform(0.1, 0.4),   # Low protocol compliance
                random.uniform(0.6, 1.0),   # High unusual access patterns
                random.uniform(0.1, 0.4),   # Low software patch level
                random.uniform(0.5, 1.0),   # High suspicious connections
                random.uniform(0.1, 0.5),   # Low geographic consistency
                random.uniform(0.6, 1.0),   # High traffic anomalies
                random.uniform(0.1, 0.4)    # Low behavioral consistency
            ]

    def _get_temporal_variation(self, time_step):
        """Add temporal variations to behavior"""
        # Simulate periodic behavior changes
        period = 100  # steps
        phase = (time_step % period) / period * 2 * math.pi

        variations = []
        for i in range(10):
            if i in [0, 2, 4, 6, 8]:  # Negative indicators
                # More variation in attack behaviors
                if self.behavior_type == "malicious":
                    var = math.sin(phase) * 0.3 * self.attack_intensity
                else:
                    var = math.sin(phase) * 0.1
            else:  # Positive indicators
                var = math.cos(phase) * 0.1
            variations.append(var)

        return variations

    def _get_context_factor(self, network_conditions):
        """Adjust behavior based on network context"""
        load, risk_level = network_conditions
        if self.behavior_type == "malicious":
            # Attackers may increase activity during high load
            return 0.1 * load * self.attack_intensity
        else:
            # Normal users might have slightly worse metrics during high load
            return -0.05 * load

class RealisticZTASimulation:
    """Realistic simulation with proper comparison"""
    def __init__(self, num_communities=4, ues_per_community=100, malicious_ratio=0.3):
        self.num_communities = num_communities
        self.communities = {}
        self.ues = {}
        self.ml_detector = None
        self.setup_communities()
        self.setup_ues(ues_per_community, malicious_ratio)
        self.train_improved_detector()

    def setup_communities(self):
        """Initialize enhanced communities"""
        for i in range(self.num_communities):
            asn = f"AS{i}"
            self.communities[asn] = EnhancedCommunity(
                community_id=f"COMM{i}",
                asn=asn,
                controller_capacity=random.randint(800, 1200)
            )

    def setup_ues(self, ues_per_community, malicious_ratio):
        """Initialize dynamic UEs"""
        ue_id = 0
        for as_node, community in self.communities.items():
            for i in range(ues_per_community):
                behavior_type = "malicious" if random.random() < malicious_ratio else "normal"
                ue = DynamicUE(f"UE{ue_id}", community, behavior_type)
                self.ues[ue.ue_id] = ue
                community.connected_ues.add(ue.ue_id)
                ue_id += 1

    def generate_realistic_training_data(self, num_samples=8000):
        """Generate more realistic training data"""
        features = []
        labels = []

        # Create more distinct patterns
        for _ in range(num_samples // 2):
            # Normal behavior with some realistic noise
            normal_features = [
                max(0, min(1, random.gauss(0.2, 0.1))),   # Low request frequency
                max(0, min(1, random.gauss(0.9, 0.05))),  # High certificate validity
                max(0, min(1, random.gauss(0.1, 0.08))),  # Low failed auth
                max(0, min(1, random.gauss(0.85, 0.1))),  # High protocol compliance
                max(0, min(1, random.gauss(0.25, 0.15))), # Low unusual patterns
                max(0, min(1, random.gauss(0.9, 0.07))),  # High patch level
                max(0, min(1, random.gauss(0.15, 0.1))),  # Low suspicious connections
                max(0, min(1, random.gauss(0.95, 0.04))), # High geo consistency
                max(0, min(1, random.gauss(0.2, 0.12))),  # Low traffic anomalies
                max(0, min(1, random.gauss(0.9, 0.06)))   # High consistency
            ]
            features.append(normal_features)
            labels.append(0.0)

            # Malicious behavior with realistic patterns
            malicious_features = [
                max(0, min(1, random.gauss(0.8, 0.15))),  # High request frequency
                max(0, min(1, random.gauss(0.3, 0.2))),   # Low certificate validity
                max(0, min(1, random.gauss(0.7, 0.15))),  # High failed auth
                max(0, min(1, random.gauss(0.25, 0.2))),  # Low protocol compliance
                max(0, min(1, random.gauss(0.8, 0.15))),  # High unusual patterns
                max(0, min(1, random.gauss(0.25, 0.18))), # Low patch level
                max(0, min(1, random.gauss(0.75, 0.2))),  # High suspicious connections
                max(0, min(1, random.gauss(0.3, 0.25))),  # Low geo consistency
                max(0, min(1, random.gauss(0.8, 0.15))),  # High traffic anomalies
                max(0, min(1, random.gauss(0.25, 0.2)))   # Low consistency
            ]
            features.append(malicious_features)
            labels.append(1.0)

        return np.array(features), np.array(labels)

    def train_improved_detector(self):
        """Train the improved ML detector"""
        print("Training improved ML attack detector...")

        features, labels = self.generate_realistic_training_data(6000)

        # Create balanced dataset
        dataset = UEBehaviorDataset(features, labels)
        dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

        self.ml_detector = ImprovedAttackDetector(input_dim=10, hidden_dim=128)
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.ml_detector.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.8)

        self.ml_detector.train()
        for epoch in range(100):
            total_loss = 0
            for batch_features, batch_labels in dataloader:
                optimizer.zero_grad()
                outputs = self.ml_detector(batch_features)
                loss = criterion(outputs.squeeze(), batch_labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            scheduler.step()
            if epoch % 20 == 0:
                print(f"Epoch {epoch}, Loss: {total_loss/len(dataloader):.4f}")

        print("Improved ML detector training completed!")

    def ml_trust_evaluation(self, behavior_features):
        """Use improved ML model for trust evaluation"""
        self.ml_detector.eval()
        with torch.no_grad():
            features_tensor = torch.FloatTensor(behavior_features).unsqueeze(0)
            trust_score = 1.0 - self.ml_detector(features_tensor).item()  # Convert to trust score
        return trust_score

    def run_comprehensive_simulation(self, num_time_steps=500):
        """Run simulation with time-varying conditions"""
        results = []

        for time_step in range(num_time_steps):
            # Vary network conditions over time
            network_phase = (time_step % 200) / 200 * 2 * math.pi
            base_load = 0.3 + 0.4 * (1 + math.sin(network_phase)) / 2
            attack_wave = 1.0 if 100 <= time_step % 200 < 150 else 0.3

            # Update community contexts
            for community in self.communities.values():
                num_connected = int(len(community.connected_ues) * (0.8 + 0.4 * random.random()))
                recent_attacks = int(5 * attack_wave * random.random())
                community.update_context(num_connected, recent_attacks, time_step)

            # Process access requests
            requests_this_step = random.randint(15, 25)
            for _ in range(requests_this_step):
                ue = random.choice(list(self.ues.values()))
                target_community = random.choice(list(self.communities.values()))

                network_conditions = (target_community.network_load, target_community.current_risk_level)
                behavior_features = ue.generate_behavior_features(time_step, network_conditions)

                # Get historical data for this UE
                historical_data = {ue.ue_id: ue.behavior_history[-10:]}

                # Evaluate using all three methods
                static_decision, static_score = target_community.evaluate_trust_static(behavior_features)
                adaptive_decision, adaptive_score = target_community.evaluate_trust_adaptive(
                    ue.ue_id, behavior_features, historical_data)
                ml_score = self.ml_trust_evaluation(behavior_features)
                ml_decision = ml_score > 0.5

                actual_normal = ue.behavior_type == "normal"

                results.append({
                    'time_step': time_step,
                    'ue_id': ue.ue_id,
                    'ue_type': ue.behavior_type,
                    'static_decision': static_decision,
                    'adaptive_decision': adaptive_decision,
                    'ml_decision': ml_decision,
                    'static_score': static_score,
                    'adaptive_score': adaptive_score,
                    'ml_score': ml_score,
                    'actual_status': actual_normal,
                    'network_load': target_community.network_load,
                    'risk_level': target_community.current_risk_level,
                    'adaptive_threshold': target_community.adaptive_threshold
                })

        return pd.DataFrame(results)

    def analyze_performance(self, results_df):
        """Comprehensive performance analysis"""
        methods = ['static_decision', 'adaptive_decision', 'ml_decision']
        performance = {}

        for method in methods:
            decisions = results_df[method]
            actual = results_df['actual_status']

            tp = np.sum((decisions == True) & (actual == True))
            tn = np.sum((decisions == False) & (actual == False))
            fp = np.sum((decisions == True) & (actual == False))
            fn = np.sum((decisions == False) & (actual == True))

            accuracy = (tp + tn) / len(decisions)
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
            false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0

            performance[method] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'false_positive_rate': false_positive_rate,
                'false_negative_rate': false_negative_rate,
                'true_positives': tp,
                'true_negatives': tn,
                'false_positives': fp,
                'false_negatives': fn
            }

        return performance

def plot_comprehensive_results(performance, results_df):
    """Create comprehensive visualization"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    # Method comparison radar chart
    methods = [m.replace('_decision', '').title() for m in performance.keys()]
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']

    metric_values = {}
    for metric in metrics:
        metric_values[metric] = [performance[method][metric] for method in performance.keys()]

    x = np.arange(len(methods))
    width = 0.2
    for i, metric in enumerate(metrics):
        ax1.bar(x + i*width, metric_values[metric], width, label=metric, alpha=0.8)

    ax1.set_xlabel('Methods')
    ax1.set_ylabel('Scores')
    ax1.set_title('Performance Metrics Comparison')
    ax1.set_xticks(x + width*1.5)
    ax1.set_xticklabels(methods)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Error rates comparison
    error_metrics = ['false_positive_rate', 'false_negative_rate']
    error_data = [[performance[method][metric] for method in performance.keys()]
                  for metric in error_metrics]

    x = np.arange(len(methods))
    ax2.bar(x - width/2, error_data[0], width, label='False Positive Rate', alpha=0.7, color='red')
    ax2.bar(x + width/2, error_data[1], width, label='False Negative Rate', alpha=0.7, color='blue')
    ax2.set_xlabel('Methods')
    ax2.set_ylabel('Error Rates')
    ax2.set_title('Error Rates Comparison')
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Performance under different network conditions
    load_bins = pd.cut(results_df['network_load'], bins=[0, 0.3, 0.6, 0.9, 1.0])
    load_performance = results_df.groupby(load_bins).apply(
        lambda x: pd.Series({
            'static_accuracy': np.mean(x['static_decision'] == x['actual_status']),
            'adaptive_accuracy': np.mean(x['adaptive_decision'] == x['actual_status']),
            'ml_accuracy': np.mean(x['ml_decision'] == x['actual_status'])
        })
    ).dropna()

    if not load_performance.empty:
        load_performance.plot(ax=ax3, marker='o', linewidth=2)
        ax3.set_title('Accuracy vs Network Load')
        ax3.set_ylabel('Accuracy')
        ax3.set_xlabel('Network Load Range')
        ax3.grid(True, alpha=0.3)
        ax3.legend(['Static', 'Adaptive', 'ML'])

    # Threshold adaptation over time
    time_avg = results_df.groupby('time_step').agg({
        'adaptive_threshold': 'mean',
        'network_load': 'mean',
        'risk_level': 'mean'
    }).rolling(window=10).mean()

    ax4.plot(time_avg.index, time_avg['adaptive_threshold'],
             label='Adaptive Threshold', linewidth=2, color='green')
    ax4.axhline(y=0.75, color='red', linestyle='--', label='Static Threshold', alpha=0.7)
    ax4.set_xlabel('Time Step')
    ax4.set_ylabel('Threshold Value')
    ax4.set_title('Threshold Adaptation Over Time')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def demonstrate_clear_improvements():
    """Run simulation and clearly demonstrate improvements"""
    print("Starting Enhanced 6G ZTA Simulation...")
    print("=" * 70)

    # Initialize simulation with more realistic parameters
    simulation = RealisticZTASimulation(
        num_communities=3,
        ues_per_community=150,
        malicious_ratio=0.35  # Higher malicious ratio to show detection capability
    )

    # Run comprehensive simulation
    print("Running comprehensive simulation with dynamic conditions...")
    results_df = simulation.run_comprehensive_simulation(400)

    # Analyze performance
    print("Analyzing performance...")
    performance = simulation.analyze_performance(results_df)

    # Print detailed results
    print("\n" + "=" * 70)
    print("COMPREHENSIVE PERFORMANCE RESULTS")
    print("=" * 70)

    for method, metrics in performance.items():
        method_name = method.replace('_decision', '').upper()
        print(f"\n{method_name} METHOD:")
        print(f"  Accuracy:    {metrics['accuracy']:.4f}")
        print(f"  Precision:   {metrics['precision']:.4f}")
        print(f"  Recall:      {metrics['recall']:.4f}")
        print(f"  F1-Score:    {metrics['f1_score']:.4f}")
        print(f"  FP Rate:     {metrics['false_positive_rate']:.4f}")
        print(f"  FN Rate:     {metrics['false_negative_rate']:.4f}")
        print(f"  False Positives: {metrics['false_positives']}")
        print(f"  False Negatives: {metrics['false_negatives']}")

    # Calculate improvements
    static_f1 = performance['static_decision']['f1_score']
    adaptive_f1 = performance['adaptive_decision']['f1_score']
    ml_f1 = performance['ml_decision']['f1_score']

    adaptive_improvement = ((adaptive_f1 - static_f1) / static_f1) * 100
    ml_improvement = ((ml_f1 - static_f1) / static_f1) * 100

    print("\n" + "=" * 70)
    print("IMPROVEMENT ANALYSIS")
    print("=" * 70)
    print(f"Static Threshold F1-Score:    {static_f1:.4f}")
    print(f"Adaptive Threshold F1-Score:  {adaptive_f1:.4f} (+{adaptive_improvement:+.1f}%)")
    print(f"ML-Based F1-Score:           {ml_f1:.4f} (+{ml_improvement:+.1f}%)")

    # Show specific limitations of static threshold
    print("\n" + "=" * 70)
    print("LIMITATIONS OF STATIC THRESHOLD DEMONSTRATED")
    print("=" * 70)

    static_metrics = performance['static_decision']
    adaptive_metrics = performance['adaptive_decision']

    print("1. INFLEXIBILITY IN CHANGING CONDITIONS:")
    print(f"   - Static threshold caused {static_metrics['false_positives']} false positives")
    print(f"   - Adaptive reduced this to {adaptive_metrics['false_positives']}")

    print("\n2. INABILITY TO CONSIDER CONTEXT:")
    print(f"   - Static missed {static_metrics['false_negatives']} attacks (false negatives)")
    print(f"   - Adaptive missed {adaptive_metrics['false_negatives']} attacks")

    print(f"\n3. POOR ADAPTATION TO NETWORK LOAD:")
    high_load_data = results_df[results_df['network_load'] > 0.7]
    if len(high_load_data) > 0:
        static_high_load_acc = np.mean(high_load_data['static_decision'] == high_load_data['actual_status'])
        adaptive_high_load_acc = np.mean(high_load_data['adaptive_decision'] == high_load_data['actual_status'])
        print(f"   - Static accuracy under high load: {static_high_load_acc:.3f}")
        print(f"   - Adaptive accuracy under high load: {adaptive_high_load_acc:.3f}")

    print(f"\n4. OVERALL PERFORMANCE GAP:")
    print(f"   - Static F1-Score: {static_metrics['f1_score']:.3f}")
    print(f"   - Adaptive F1-Score: {adaptive_metrics['f1_score']:.3f}")
    print(f"   - ML F1-Score: {performance['ml_decision']['f1_score']:.3f}")

    # Plot results
    print("\nGenerating comprehensive visualizations...")
    plot_comprehensive_results(performance, results_df)

    return performance, results_df

if __name__ == "__main__":
    performance, results_df = demonstrate_clear_improvements()
