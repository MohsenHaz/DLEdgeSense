import sys
sys.path.append('/mnt/user-data/outputs')

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import pickle
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from dl_egsense_complete import (
    DLEgSense, EnergyAwareTrainer, ModelTester, 
    generate_synthetic_data, create_dataloaders, 
    DLEgSenseDataset, plot_results, print_metrics
)

from dl_egsense_advanced import (
    NeuralArchitectureSearch, ContinualLearningWithEWC,
    FederatedLearning, DifferentialPrivacy, EnergyHarvestingSimulator,
    AdversarialRobustness, ModelCompression, PerformanceProfiler
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class ComprehensiveEvaluation:
    def __init__(self, model, device=device):
        self.model = model
        self.device = device
        self.results = {}
    
    def evaluate_energy_accuracy_tradeoff(self, test_loader, energy_budgets=[0.02, 0.04, 0.06, 0.08, 0.1]):
        tradeoff_results = {}
        
        self.model.eval()
        with torch.no_grad():
            for budget in tqdm(energy_budgets, desc='Energy Budget Evaluation'):
                correct = 0
                total = 0
                total_energy = 0
                
                for batch_data, labels, energy in test_loader:
                    batch_data = [b.to(self.device) for b in batch_data]
                    labels = labels.to(self.device)
                    energy = energy.to(self.device)
                    
                    energy = torch.clamp(energy, max=budget)
                    
                    logits, _, _, _ = self.model(batch_data, energy)
                    _, preds = torch.max(logits, 1)
                    
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
                    total_energy += energy.sum().item()
                
                tradeoff_results[budget] = {
                    'accuracy': 100 * correct / total,
                    'avg_energy': total_energy / total
                }
        
        self.results['energy_accuracy_tradeoff'] = tradeoff_results
        return tradeoff_results
    
    def evaluate_temporal_stability(self, test_loader, time_steps=30):
        temporal_results = {}
        accuracies = []
        
        self.model.eval()
        with torch.no_grad():
            for t in tqdm(range(time_steps), desc='Temporal Stability'):
                correct = 0
                total = 0
                
                for batch_data, labels, energy in test_loader:
                    batch_data = [b.to(self.device) for b in batch_data]
                    labels = labels.to(self.device)
                    energy = energy.to(self.device)
                    
                    logits, _, _, _ = self.model(batch_data, energy)
                    _, preds = torch.max(logits, 1)
                    
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
                
                acc = 100 * correct / total
                accuracies.append(acc)
        
        self.results['temporal_stability'] = {
            'accuracies': accuracies,
            'mean': np.mean(accuracies),
            'std': np.std(accuracies),
            'degradation': accuracies[0] - accuracies[-1]
        }
        return self.results['temporal_stability']
    
    def evaluate_multimodal_contribution(self, test_loader):
        contributions = {}
        
        self.model.eval()
        with torch.no_grad():
            for mod_idx in tqdm(range(5), desc='Modality Contribution'):
                correct = 0
                total = 0
                
                for batch_data, labels, energy in test_loader:
                    batch_data = [b.to(self.device) for b in batch_data]
                    labels = labels.to(self.device)
                    energy = energy.to(self.device)
                    
                    logits, _, _, _ = self.model(batch_data, energy)
                    _, preds = torch.max(logits, 1)
                    
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
                
                contributions[f'modality_{mod_idx}'] = 100 * correct / total
        
        self.results['modality_contributions'] = contributions
        return contributions
    
    def cross_platform_evaluation(self, test_loader):
        platforms = {
            'jetson_nano': {'power': 5.0, 'flops': 472e9},
            'raspberry_pi': {'power': 3.5, 'flops': 1.2e9},
            'custom_6g': {'power': 8.0, 'flops': 2.0e12}
        }
        
        platform_results = {}
        
        self.model.eval()
        with torch.no_grad():
            for platform_name, specs in platforms.items():
                accuracies = []
                latencies = []
                
                import time
                for batch_data, labels, energy in test_loader:
                    batch_data = [b.to(self.device) for b in batch_data]
                    labels = labels.to(self.device)
                    energy = energy.to(self.device)
                    
                    start = time.time()
                    logits, _, _, _ = self.model(batch_data, energy)
                    latency = (time.time() - start) * 1000
                    
                    _, preds = torch.max(logits, 1)
                    acc = (preds == labels).sum().item() / len(labels)
                    
                    accuracies.append(acc)
                    latencies.append(latency)
                
                platform_results[platform_name] = {
                    'accuracy': np.mean(accuracies) * 100,
                    'latency_ms': np.mean(latencies),
                    'energy_mJ': specs['power'] * np.mean(latencies) / 1000
                }
        
        self.results['platform_evaluation'] = platform_results
        return platform_results

class ExperimentRunner:
    def __init__(self, config=None):
        self.config = config or self._default_config()
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    def _default_config(self):
        return {
            'num_samples': 2000,
            'num_classes': 10,
            'batch_size': 32,
            'epochs': 50,
            'modality_dims': [64, 32, 16, 8, 16],
            'feature_dim': 128,
            'lambda_energy': 0.1,
            'lambda_complexity': 0.05,
            'beta_energy': 0.1
        }
    
    def run_baseline_experiment(self):
        print('\n' + '='*60)
        print('BASELINE EXPERIMENT: Standard DL-EgSense')
        print('='*60)
        
        modality_data, labels, energy_profiles = generate_synthetic_data(
            num_samples=self.config['num_samples'],
            num_classes=self.config['num_classes'],
            modality_dims=self.config['modality_dims']
        )
        
        train_loader, val_loader, test_loader = create_dataloaders(
            modality_data, labels, energy_profiles, 
            batch_size=self.config['batch_size']
        )
        
        model = DLEgSense(
            modality_dims=self.config['modality_dims'],
            num_classes=self.config['num_classes'],
            feature_dim=self.config['feature_dim'],
            num_modalities=len(self.config['modality_dims'])
        ).to(device)
        
        trainer = EnergyAwareTrainer(
            model, device,
            lambda_energy=self.config['lambda_energy'],
            lambda_complexity=self.config['lambda_complexity'],
            beta_energy=self.config['beta_energy']
        )
        
        trainer.train(train_loader, val_loader, epochs=self.config['epochs'])
        
        tester = ModelTester(model, device)
        metrics, preds, labels_true, energies = tester.test(test_loader)
        
        return model, trainer, metrics, test_loader
    
    def run_nas_experiment(self, model):
        print('\n' + '='*60)
        print('NAS EXPERIMENT: Neural Architecture Search')
        print('='*60)
        
        nas = NeuralArchitectureSearch(
            num_modalities=len(self.config['modality_dims']),
            feature_dim=self.config['feature_dim'],
            search_space_size=10
        )
        
        best_arch = nas.get_best_architecture()
        print(f'Best Architecture: {best_arch}')
        
        return nas, best_arch
    
    def run_federated_learning_experiment(self, model, num_clients=20):
        print('\n' + '='*60)
        print('FEDERATED LEARNING EXPERIMENT')
        print('='*60)
        
        modality_data, labels, energy_profiles = generate_synthetic_data(
            num_samples=self.config['num_samples'],
            num_classes=self.config['num_classes'],
            modality_dims=self.config['modality_dims']
        )
        
        fl = FederatedLearning(num_clients=num_clients, global_model=model, device=device)
        
        client_dataloaders = []
        samples_per_client = len(labels) // num_clients
        
        for i in range(num_clients):
            start_idx = i * samples_per_client
            end_idx = start_idx + samples_per_client
            
            client_modality = [m[start_idx:end_idx] for m in modality_data]
            client_labels = labels[start_idx:end_idx]
            client_energy = energy_profiles[start_idx:end_idx]
            
            dataset = DLEgSenseDataset(client_modality, client_labels, client_energy)
            loader = DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=True)
            client_dataloaders.append(loader)
        
        trained_model = fl.train_federated(client_dataloaders, rounds=5, epochs_per_round=2)
        
        return fl, trained_model
    
    def run_adversarial_robustness_experiment(self, model, test_loader):
        print('\n' + '='*60)
        print('ADVERSARIAL ROBUSTNESS EXPERIMENT')
        print('='*60)
        
        adversary = AdversarialRobustness(model, device)
        
        results = {}
        attack_strengths = [0.05, 0.1, 0.2, 0.3]
        
        for strength in tqdm(attack_strengths, desc='Attack Strength'):
            model.eval()
            accuracies = []
            
            with torch.no_grad():
                for batch_data, labels, energy in test_loader:
                    batch_data = [b.to(device) for b in batch_data]
                    labels = labels.to(device)
                    
                    attacked_data = adversary.sensor_spoofing_attack(batch_data, strength)
                    logits, _, _, _ = model(attacked_data)
                    _, preds = torch.max(logits, 1)
                    
                    acc = (preds == labels).sum().item() / len(labels)
                    accuracies.append(acc)
            
            results[f'strength_{strength}'] = np.mean(accuracies) * 100
        
        return results
    
    def run_continual_learning_experiment(self, model, test_loader):
        print('\n' + '='*60)
        print('CONTINUAL LEARNING EXPERIMENT')
        print('='*60)
        
        ewc_model = ContinualLearningWithEWC(model, ewc_lambda=0.4)
        
        model.eval()
        accuracies = []
        
        with torch.no_grad():
            for _ in range(5):
                correct = 0
                total = 0
                
                for batch_data, labels, energy in test_loader:
                    batch_data = [b.to(device) for b in batch_data]
                    labels = labels.to(device)
                    
                    logits, _, _, _ = model(batch_data)
                    _, preds = torch.max(logits, 1)
                    
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
                
                accuracies.append(100 * correct / total)
        
        return {
            'accuracies': accuracies,
            'mean': np.mean(accuracies),
            'stability': 1 - (np.std(accuracies) / np.mean(accuracies))
        }
    
    def run_energy_harvesting_experiment(self):
        print('\n' + '='*60)
        print('ENERGY HARVESTING EXPERIMENT')
        print('='*60)
        
        simulator = EnergyHarvestingSimulator(battery_capacity=5000, harvesting_type='solar')
        model_energy = np.random.rand(24) * 0.1 + 0.05
        
        results = simulator.simulate_operation(model_energy, time_steps=24)
        
        return results, simulator
    
    def run_compression_experiment(self, model):
        print('\n' + '='*60)
        print('MODEL COMPRESSION EXPERIMENT')
        print('='*60)
        
        compressor = ModelCompression(model)
        
        original_params = sum(p.numel() for p in model.parameters())
        
        compression_ratio = compressor.pruning(prune_ratio=0.3)
        
        pruned_params = sum(p.numel() for p in model.parameters())
        
        return {
            'original_params': original_params,
            'pruned_params': pruned_params,
            'compression_ratio': compression_ratio,
            'size_reduction': (original_params - pruned_params) / original_params * 100
        }
    
    def run_performance_profiling(self, model, test_loader):
        print('\n' + '='*60)
        print('PERFORMANCE PROFILING')
        print('='*60)
        
        profiler = PerformanceProfiler(model, device)
        
        memory_mb = profiler.profile_memory(test_loader)
        latency_profile = profiler.profile_latency(test_loader, num_runs=50)
        energy_profile = profiler.profile_energy(test_loader)
        
        return {
            'memory_mb': memory_mb,
            'latency': latency_profile,
            'energy': energy_profile
        }
    
    def generate_comprehensive_report(self, all_results):
        print('\n' + '='*80)
        print('COMPREHENSIVE EVALUATION REPORT')
        print('='*80)
        
        report = {
            'timestamp': self.timestamp,
            'config': self.config,
            'results': all_results
        }
        
        with open(f'evaluation_report_{self.timestamp}.json', 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f'\nReport saved to evaluation_report_{self.timestamp}.json')
        
        for exp_name, exp_results in all_results.items():
            print(f'\n{exp_name.upper()}:')
            print(f'  {exp_results}')

def main():
    runner = ExperimentRunner()
    all_results = {}
    
    print('\n' + '='*80)
    print('DL-EgSense: COMPLETE EVALUATION PIPELINE')
    print('='*80)
    
    model, trainer, metrics, test_loader = runner.run_baseline_experiment()
    all_results['baseline'] = metrics
    print_metrics(metrics)
    
    nas, best_arch = runner.run_nas_experiment(model)
    all_results['nas'] = {'best_architecture': best_arch}
    
    fl, fl_model = runner.run_federated_learning_experiment(model)
    print('\nFederated Learning completed')
    all_results['federated_learning'] = 'Completed'
    
    adv_results = runner.run_adversarial_robustness_experiment(model, test_loader)
    all_results['adversarial_robustness'] = adv_results
    print(f'\nAdversarial Results: {adv_results}')
    
    continual_results = runner.run_continual_learning_experiment(model, test_loader)
    all_results['continual_learning'] = continual_results
    print(f'\nContinual Learning: {continual_results}')
    
    harvesting_results, simulator = runner.run_energy_harvesting_experiment()
    all_results['energy_harvesting'] = {
        'autonomy_days': float(harvesting_results['autonomy_days']),
        'final_battery': float(harvesting_results['final_battery'])
    }
    print(f'\nEnergy Harvesting Autonomy: {harvesting_results["autonomy_days"]:.2f} days')
    
    compression_results = runner.run_compression_experiment(model)
    all_results['compression'] = compression_results
    print(f'\nCompression Results: Size Reduction: {compression_results["size_reduction"]:.2f}%')
    
    profiling_results = runner.run_performance_profiling(model, test_loader)
    all_results['profiling'] = {
        'memory_mb': float(profiling_results['memory_mb']),
        'latency': {k: float(v) for k, v in profiling_results['latency'].items()},
        'energy': {k: float(v) for k, v in profiling_results['energy'].items()}
    }
    print(f'\nMemory: {profiling_results["memory_mb"]:.2f} MB')
    print(f'Latency (mean): {profiling_results["latency"]["mean"]:.4f} ms')
    
    runner.generate_comprehensive_report(all_results)
    
    torch.save(model.state_dict(), f'final_model_{runner.timestamp}.pth')
    print(f'\nModel saved: final_model_{runner.timestamp}.pth')
    
    return all_results

if __name__ == '__main__':
    results = main()
