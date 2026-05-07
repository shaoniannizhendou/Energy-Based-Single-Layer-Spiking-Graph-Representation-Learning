import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops
from layers import apply_spike_fn, StrictEnergyAttention, StrictSpikingHopfield
from torch.utils.checkpoint import checkpoint

# ==========================================
# ==========================================
class StrictSGET(torch.nn.Module):
  
    def __init__(self, in_features, num_classes, hidden_dim=64, time_steps=12, dt=1.0, tau=2.0, 
                 dropout_p=0.6, hidden_dropout_p=0.5, use_I2=True, energy_mode="continuous",
                 use_external=True, use_internal=True, use_attention=True, use_hopfield=True,
                 forward_threshold="hard", use_checkpoint=True, use_hidden_spike=True):
        super().__init__()
        self.time_steps = time_steps
        self.dt = dt
        self.tau = tau
        self.dropout_p = dropout_p               
        self.hidden_dropout_p = hidden_dropout_p  
        self.energy_mode = energy_mode
        self.use_external = bool(use_external)
        self.use_internal = bool(use_internal)
        self.use_attention = bool(use_attention)
        self.use_hopfield = bool(use_hopfield)
        self.forward_threshold = forward_threshold
        self.use_checkpoint = bool(use_checkpoint)
        self.use_hidden_spike = bool(use_hidden_spike)

        self.encoder = nn.Linear(in_features, hidden_dim)
        self.norm_ext = nn.LayerNorm(hidden_dim)
        self.norm_state = nn.LayerNorm(hidden_dim)

        self.energy_attn = StrictEnergyAttention(hidden_dim, use_I2)
        self.energy_hopfield = StrictSpikingHopfield(
            hidden_dim,
            hidden_dim * 4,
            forward_threshold=forward_threshold,
            use_hidden_spike=use_hidden_spike,
        )
        
        self.v_th = nn.Parameter(torch.tensor(1.0))
        self.readout = nn.Linear(hidden_dim, num_classes)
        

        self.energy_trajectory = []          
        self.state_trajectory = []           #  
        self.node_energy_trajectory = []     # 
        self.spike_trajectory = []
        self.dirichlet_energy_trajectory = [] # 
        self.energy_components = {'kinetic': [], 'potential_internal': [], 'potential_ext': []}

    @staticmethod
    def _dirichlet_energy_graph_average(edge_index, energy_state, num_nodes):
        """
        True graph-averaged Dirichlet energy:
            E_D = (1 / N) * sum_{(i,j) in E_undirected} ||x_i - x_j||^2
        We explicitly deduplicate undirected edges so the value does not depend
        on whether the graph stores both directions.
        """
        src, dst = edge_index
        non_self = src != dst
        src = src[non_self]
        dst = dst[non_self]
        undirected_src = torch.minimum(src, dst)
        undirected_dst = torch.maximum(src, dst)
        undirected_edges = torch.stack([undirected_src, undirected_dst], dim=0)
        unique_edges = torch.unique(undirected_edges, dim=1)
        unique_src, unique_dst = unique_edges
        return ((energy_state[unique_src] - energy_state[unique_dst]) ** 2).sum() / num_nodes

    def single_step(self, mem, spike_sum, I_ext, edge_index, alpha):
        g = mem
        spike = apply_spike_fn(
            g - self.v_th,
            alpha,
            forward_threshold=self.forward_threshold,
        )
        new_spike_sum = spike_sum + spike 
        
        I_ATT = self.energy_attn(spike, edge_index) if self.use_attention else torch.zeros_like(mem)
        I_HN = self.energy_hopfield(spike, alpha) if self.use_hopfield else torch.zeros_like(mem)
        I_internal = I_HN + I_ATT if self.use_internal else torch.zeros_like(mem)
        I_drive = I_ext if self.use_external else torch.zeros_like(I_ext)
        
        new_mem = (1 - self.dt / self.tau) * mem + (self.dt / self.tau) * (I_drive + I_internal)
        
        return new_mem, new_spike_sum, spike, I_internal, I_drive

    def _get_energy_state(self, mem, spike):

        if self.energy_mode == "discrete":
            return spike.float()
        return torch.sigmoid(mem - self.v_th)

    def forward(self, data, alpha=2.0, return_trajectory=False):

        x, edge_index = data.x, data.edge_index
        num_nodes = x.size(0)
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        

        x = F.dropout(x, p=self.dropout_p, training=self.training)
        I_ext = self.norm_ext(self.encoder(x))
        

        I_ext = F.dropout(I_ext, p=self.hidden_dropout_p, training=self.training)
        
        mem = torch.zeros_like(I_ext)
        spike_sum = torch.zeros_like(I_ext)
        

        record_physics = (not self.training) or return_trajectory
        if record_physics:
            self.energy_trajectory = []
            self.state_trajectory = [] 
            self.node_energy_trajectory = [] 
            self.spike_trajectory = []
            self.dirichlet_energy_trajectory = [] 
            self.energy_components = {'kinetic': [], 'potential_internal': [], 'potential_ext': []}

        if self.use_checkpoint:
    
            mem.requires_grad_(True)
            spike_sum.requires_grad_(True)

        for t in range(self.time_steps):
            if self.training and self.use_checkpoint:
             
                mem, spike_sum, spike, I_internal, I_drive = checkpoint(
                    self.single_step,
                    mem, spike_sum, I_ext, edge_index, alpha,
                    use_reentrant=False
                )
            else:
           
                mem, spike_sum, spike, I_internal, I_drive = self.single_step(
                    mem, spike_sum, I_ext, edge_index, alpha
                )
            

            if record_physics:
                self.spike_trajectory.append(spike.detach().cpu())
                
     
                s_continuous = torch.sigmoid(mem - self.v_th)
                self.state_trajectory.append(s_continuous.detach().cpu())
                energy_state = self._get_energy_state(mem, spike)

                # Dirichlet probe now uses raw membrane potentials only.
                dirichlet_e = self._dirichlet_energy_graph_average(edge_index, mem, num_nodes)
                self.dirichlet_energy_trajectory.append(dirichlet_e.item())
                
     
                eps = 1e-7
                E_kinetic_node = (energy_state * torch.log(energy_state + eps) + 
                                  (1 - energy_state) * torch.log(1 - energy_state + eps)).sum(dim=1)
                E_potential_ext_node = (energy_state * I_drive).sum(dim=1)
                E_potential_internal_node = 0.5 * (energy_state * I_internal).sum(dim=1)
                
            
                E_t_node = E_kinetic_node - E_potential_internal_node - E_potential_ext_node
                
 
                self.node_energy_trajectory.append(E_t_node.detach().cpu())
                
            
                E_t_system = E_t_node.sum().item() / num_nodes
                self.energy_trajectory.append(E_t_system)
                
                self.energy_components['kinetic'].append(E_kinetic_node.sum().item() / num_nodes)
                self.energy_components['potential_internal'].append(E_potential_internal_node.sum().item() / num_nodes)
                self.energy_components['potential_ext'].append(E_potential_ext_node.sum().item() / num_nodes)
                

  
        spike_dropped = F.dropout(spike, p=self.hidden_dropout_p, training=self.training)
        final_out = self.readout(spike_dropped) 
        
        logits = F.log_softmax(final_out, dim=1)
        

        if return_trajectory:
            stacked_states = torch.stack(self.state_trajectory)
            stacked_node_energies = torch.stack(self.node_energy_trajectory)
            system_energy_traj = torch.tensor(self.energy_trajectory, device=stacked_states.device)
            dirichlet_energy_traj = torch.tensor(self.dirichlet_energy_trajectory, device=stacked_states.device)
            
            return logits, stacked_states, stacked_node_energies, system_energy_traj, dirichlet_energy_traj
            
        return logits
