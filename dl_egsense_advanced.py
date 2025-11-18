import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
from copy import deepcopy
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class NeuralArchitectureSearch(nn.Module):
    def __init__(self, num_modalities=5, feature_dim=128, search_space_size=10):
        super().__init__()
        self.num_modalities = num_modalities
        self.feature_dim = feature_dim
        self.search_space_size = search_space_size
        
        self.arch_params = nn.ParameterList([
            nn.Parameter(torch.ones(search_space_size) / search_space_size)
            for _ in range(num_modalities)
        ])
        
        self.modality_options = nn.ModuleList([
            nn.ModuleList([
                self._create_candidate(i, j) for j in range(search_space_size)
            ]) for i in range(num_modalities)
        ])
    
    def _create_candidate(self, modality_idx, candidate_idx):
        if modality_idx == 0:
            layers = 2 + candidate_idx // 2
            channels = 32 * (2 ** (candidate_idx % 3))
        else:
            layers = 1 + candidate_idx // 3
            channels = 16 * (2 ** (candidate_idx % 4))
        
        net = nn.Sequential()
        for i in range(layers):
            if i == 0:
                net.add_module(f'layer_{i}', nn.Linear(64, channels))
            else:
                net.add_module(f'layer_{i}', nn.Linear(channels, channels))
            net.add_module(f'relu_{i}', nn.ReLU())
        
        net.add_module('output', nn.Linear(channels, self.feature_dim))
        return net
    
    def forward(self, modality_inputs):
        outputs = []
        for i, (inp, params, options) in enumerate(
            zip(modality_inputs, self.arch_params, self.modality_options)
        ):
            arch_weights = F.softmax(params, dim=0)
            weighted_out = sum(
                w * opt(inp) for w, opt in zip(arch_weights, options)
            )
            outputs.append(weighted_out)
        return torch.stack(outputs)
    
    def get_best_architecture(self):
        best_archs = []
        for params in self.arch_params:
            idx = torch.argmax(params)
            best_archs.append(idx.item())
        return best_archs

class ContinualLearningWithEWC(nn.Module):
    def __init__(self, model, ewc_lambda=0.4):
        super().__init__()
        self.model = model
        self.ewc_lambda = ewc_lambda
        self.fisher_information = {}
        self.previous_weights = {}
    
    def compute_fisher_information(self, dataloader, criterion):
        fisher = {}
        model = self.model
        
        for name, param in model.named_parameters():
            fisher[name] = torch.zeros_like(param)
        
        model.eval()
        for batch_data, labels, energy in tqdm(dataloader, desc='Computing Fisher'):
            batch_data = [b.to(device) for b in batch_data]
            labels = labels.to(device)
            energy = energy.to(device)
            
            model.zero_grad()
            logits, _, _, _ = model(batch_data, energy)
            loss = criterion(logits, labels)
            loss.backward()
            
            for name, param in model.named_parameters():
                if param.grad is not None:
                    fisher[name] += param.grad ** 2
        
        for name in fisher:
            fisher[name] /= len(dataloader)
            fisher[name] = torch.clamp(fisher[name], min=1e-8)
        
        self.fisher_information = fisher
        
        for name, param in model.named_parameters():
            self.previous_weights[name] = param.clone().detach()
    
    def compute_ewc_loss(self):
        ewc_loss = 0
        for name, param in self.model.named_parameters():
            if name in self.fisher_information:
                ewc_loss += (self.fisher_information[name] * 
                           (param - self.previous_weights[name]) ** 2).sum()
        return self.ewc_lambda * ewc_loss

class FederatedLearning:
    def __init__(self, num_clients=20, global_model=None, device=device):
        self.num_clients = num_clients
        self.global_model = global_model
        self.device = device
        self.client_models = [deepcopy(global_model) for _ in range(num_clients)]
        self.client_optimizers = [optim.Adam(m.parameters(), lr=0.001) for m in self.client_models]
    
    def client_update(self, client_id, dataloader, epochs=2):
        model = self.client_models[client_id]
        optimizer = self.client_optimizers[client_id]
        criterion = nn.CrossEntropyLoss()
        
        model.train()
        for epoch in range(epochs):
            for batch_data, labels, energy in dataloader:
                batch_data = [b.to(self.device) for b in batch_data]
                labels = labels.to(self.device)
                energy = energy.to(self.device)
                
                optimizer.zero_grad()
                logits, _, _, _ = model(batch_data, energy)
                loss = criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
    
    def fedavg_aggregation(self):
        global_state = self.global_model.state_dict()
        
        avg_state = {}
        for key in global_state.keys():
            avg_state[key] = torch.zeros_like(global_state[key])
            
            for client_model in self.client_models:
                avg_state[key] += client_model.state_dict()[key]
            
            avg_state[key] /= self.num_clients
        
        self.global_model.load_state_dict(avg_state)
        
        for client_model in self.client_models:
            client_model.load_state_dict(avg_state)
    
    def train_federated(self, client_dataloaders, rounds=10, epochs_per_round=2):
        for round_num in range(rounds):
            print(f'Federated Learning Round {round_num + 1}/{rounds}')
            
            for client_id in tqdm(range(self.num_clients), desc='Client Updates'):
                if client_id < len(client_dataloaders):
                    self.client_update(client_id, client_dataloaders[client_id], epochs_per_round)
            
            self.fedavg_aggregation()
            print(f'Round {round_num + 1} completed - Models aggregated')
        
        return self.global_model

class DifferentialPrivacy:
    def __init__(self, epsilon=1.0, delta=1e-5, sensitivity=1.0):
        self.epsilon = epsilon
        self.delta = delta
        self.sensitivity = sensitivity
    
    def add_laplace_noise(self, gradients):
        scale = self.sensitivity / self.epsilon
        noise = torch.from_numpy(
            np.random.laplace(0, scale, size=gradients.shape)
        ).float()
        return gradients + noise
    
    def add_gaussian_noise(self, gradients):
        sigma = np.sqrt(2 * np.log(1.25 / self.delta)) * self.sensitivity / self.epsilon
        noise = torch.randn_like(gradients) * sigma
        return gradients + noise
    
    def apply_differential_privacy(self, model, epsilon=None):
        if epsilon is not None:
            self.epsilon = epsilon
        
        for param in model.parameters():
            if param.grad is not None:
                param.grad = self.add_gaussian_noise(param.grad)

class EnergyHarvestingSimulator:
    def __init__(self, battery_capacity=5000, harvesting_type='solar'):
        self.battery_capacity = battery_capacity
        self.current_battery = battery_capacity
        self.harvesting_type = harvesting_type
        self.energy_history = []
        self.battery_history = []
    
    def simulate_harvesting(self, time_steps=24, efficiency=0.85):
        harvested_energy = []
        
        for t in range(time_steps):
            if self.harvesting_type == 'solar':
                if 6 <= t < 18:
                    base_energy = 100 * np.sin((t - 6) * np.pi / 12)
                else:
                    base_energy = 0
            elif self.harvesting_type == 'rf':
                base_energy = 30 + 10 * np.sin(t * np.pi / 12)
            else:
                base_energy = 50
            
            harvested = base_energy * efficiency
            harvested_energy.append(max(0, harvested))
        
        return np.array(harvested_energy)
    
    def simulate_consumption(self, model_energy_profile, time_steps=24):
        consumption = []
        for t in range(time_steps):
            base_consumption = np.mean(model_energy_profile)
            noise = base_consumption * 0.1 * np.random.randn()
            consumption.append(max(0, base_consumption + noise))
        return np.array(consumption)
    
    def simulate_operation(self, model_energy_profile, time_steps=24):
        harvested = self.simulate_harvesting(time_steps)
        consumed = self.simulate_consumption(model_energy_profile, time_steps)
        
        battery_levels = []
        for t in range(time_steps):
            self.current_battery += harvested[t]
            self.current_battery -= consumed[t]
            self.current_battery = np.clip(self.current_battery, 0, self.battery_capacity)
            battery_levels.append(self.current_battery)
        
        return {
            'harvested': harvested,
            'consumed': consumed,
            'battery_levels': np.array(battery_levels),
            'total_harvested': np.sum(harvested),
            'total_consumed': np.sum(consumed),
            'final_battery': self.current_battery,
            'autonomy_days': (self.current_battery / np.mean(consumed)) / 24 if np.mean(consumed) > 0 else float('inf')
        }

class AdversarialRobustness:
    def __init__(self, model, device=device):
        self.model = model
        self.device = device
    
    def sensor_spoofing_attack(self, modality_inputs, attack_strength=0.1):
        perturbed = []
        for mod in modality_inputs:
            noise = torch.randn_like(mod) * attack_strength
            perturbed_mod = mod + noise
            perturbed.append(perturbed_mod)
        return perturbed
    
    def data_poisoning_attack(self, labels, poison_ratio=0.1):
        num_samples = len(labels)
        num_poison = int(num_samples * poison_ratio)
        poison_idx = np.random.choice(num_samples, size=num_poison, replace=False)
        
        poisoned_labels = labels.clone()
        for idx in poison_idx:
            num_classes = torch.max(labels).item() + 1
            poisoned_labels[idx] = np.random.randint(0, num_classes)
        
        return poisoned_labels
    
    def evaluate_adversarial_robustness(self, modality_inputs, labels, attack_type='spoofing', strength=0.1):
        if attack_type == 'spoofing':
            attacked_inputs = self.sensor_spoofing_attack(modality_inputs, strength)
        else:
            attacked_inputs = modality_inputs
        
        self.model.eval()
        with torch.no_grad():
            logits, _, _, _ = self.model(attacked_inputs)
            _, preds = torch.max(logits, 1)
        
        accuracy = (preds == labels).sum().item() / len(labels)
        return accuracy

class ModelCompression:
    def __init__(self, model):
        self.model = model
        self.original_size = sum(p.numel() for p in model.parameters())
    
    def knowledge_distillation(self, teacher_model, student_model, dataloader, temperature=4.0, alpha=0.7):
        teacher_model.eval()
        student_model.train()
        
        optimizer = optim.Adam(student_model.parameters(), lr=0.001)
        criterion_kl = nn.KLDivLoss(reduction='batchmean')
        criterion_ce = nn.CrossEntropyLoss()
        
        for epoch in range(5):
            total_loss = 0
            for batch_data, labels, energy in tqdm(dataloader, desc=f'Distillation Epoch {epoch+1}'):
                batch_data = [b.to(device) for b in batch_data]
                labels = labels.to(device)
                energy = energy.to(device)
                
                with torch.no_grad():
                    teacher_logits, _, _, _ = teacher_model(batch_data, energy)
                
                student_logits, _, _, _ = student_model(batch_data, energy)
                
                teacher_soft = F.softmax(teacher_logits / temperature, dim=1)
                student_soft = F.log_softmax(student_logits / temperature, dim=1)
                
                kl_loss = criterion_kl(student_soft, teacher_soft)
                ce_loss = criterion_ce(student_logits, labels)
                
                loss = alpha * kl_loss + (1 - alpha) * ce_loss
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
        
        return student_model
    
    def pruning(self, prune_ratio=0.3):
        total_params = 0
        pruned_params = 0
        
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear) or isinstance(module, nn.Conv1d):
                total_params += module.weight.numel()
                
                threshold = np.percentile(
                    module.weight.data.cpu().numpy().flatten(),
                    prune_ratio * 100
                )
                
                mask = torch.abs(module.weight.data) > threshold
                module.weight.data[~mask] = 0
                
                pruned_params += (~mask).sum().item()
        
        compression_ratio = 1 - (pruned_params / total_params) if total_params > 0 else 0
        return compression_ratio
    
    def quantization_aware_training(self, dataloader, epochs=5):
        self.model.train()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            total_loss = 0
            for batch_data, labels, energy in tqdm(dataloader, desc=f'QAT Epoch {epoch+1}'):
                batch_data = [b.to(device) for b in batch_data]
                labels = labels.to(device)
                energy = energy.to(device)
                
                logits, _, _, _ = self.model(batch_data, energy)
                loss = criterion(logits, labels)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()

class PerformanceProfiler:
    def __init__(self, model, device=device):
        self.model = model
        self.device = device
    
    def profile_memory(self, dataloader):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        
        self.model.eval()
        with torch.no_grad():
            for batch_data, _, energy in dataloader:
                batch_data = [b.to(self.device) for b in batch_data]
                energy = energy.to(self.device)
                
                _ = self.model(batch_data, energy)
                break
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            memory_used = torch.cuda.max_memory_allocated() / (1024 ** 2)
            return memory_used
        return 0
    
    def profile_latency(self, dataloader, num_runs=10):
        import time
        
        self.model.eval()
        latencies = []
        
        with torch.no_grad():
            for batch_data, _, energy in dataloader:
                batch_data = [b.to(self.device) for b in batch_data]
                energy = energy.to(self.device)
                
                for _ in range(num_runs):
                    start = time.time()
                    _ = self.model(batch_data, energy)
                    latencies.append((time.time() - start) * 1000)
                break
        
        return {
            'mean': np.mean(latencies),
            'std': np.std(latencies),
            'min': np.min(latencies),
            'max': np.max(latencies),
            'p95': np.percentile(latencies, 95),
            'p99': np.percentile(latencies, 99)
        }
    
    def profile_energy(self, dataloader, power_consumption=5.0):
        latencies = self.profile_latency(dataloader, num_runs=100)
        mean_latency_sec = latencies['mean'] / 1000
        energy_per_inference = power_consumption * mean_latency_sec / 1000
        
        return {
            'energy_per_inference_mJ': energy_per_inference,
            'power_consumption_mW': power_consumption,
            'avg_latency_ms': latencies['mean']
        }
    
    def profile_flops(self):
        from fvcore.nn import FlopCounterMode
        
        total_flops = 0
        try:
            with FlopCounterMode(self.model) as flop_counter:
                dummy_input = torch.randn(1, 64).to(self.device)
                _ = self.model([dummy_input] * 5)
                total_flops = flop_counter.flop_counts['Global']
        except:
            print("FlopCounter not available, skipping FLOP profiling")
        
        return total_flops
