import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.utils import add_self_loops

from layers import StrictEnergyAttention, StrictSpikingHopfield, apply_spike_fn


class StrictSGET(torch.nn.Module):
    def __init__(
        self,
        in_features,
        num_classes,
        hidden_dim=64,
        time_steps=12,
        dt=1.0,
        tau=2.0,
        dropout_p=0.6,
        hidden_dropout_p=0.5,
        use_I2=True,
        energy_mode="continuous",
        use_external=True,
        use_internal=True,
        use_attention=True,
        use_hopfield=True,
        forward_threshold="hard",
        use_checkpoint=True,
        use_hidden_spike=True,
    ):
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

    def single_step(self, mem, spike_sum, i_ext, edge_index, alpha):
        spike = apply_spike_fn(
            mem - self.v_th,
            alpha,
            forward_threshold=self.forward_threshold,
        )
        new_spike_sum = spike_sum + spike

        i_att = self.energy_attn(spike, edge_index) if self.use_attention else torch.zeros_like(mem)
        i_hop = self.energy_hopfield(spike, alpha) if self.use_hopfield else torch.zeros_like(mem)
        i_internal = i_hop + i_att if self.use_internal else torch.zeros_like(mem)
        i_drive = i_ext if self.use_external else torch.zeros_like(i_ext)

        new_mem = (1 - self.dt / self.tau) * mem + (self.dt / self.tau) * (i_drive + i_internal)
        return new_mem, new_spike_sum, spike

    def forward(self, data, alpha=2.0):
        x, edge_index = data.x, data.edge_index
        num_nodes = x.size(0)
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)

        x = F.dropout(x, p=self.dropout_p, training=self.training)
        i_ext = self.norm_ext(self.encoder(x))
        i_ext = F.dropout(i_ext, p=self.hidden_dropout_p, training=self.training)

        mem = torch.zeros_like(i_ext)
        spike_sum = torch.zeros_like(i_ext)

        if self.use_checkpoint:
            mem.requires_grad_(True)
            spike_sum.requires_grad_(True)

        for _ in range(self.time_steps):
            if self.training and self.use_checkpoint:
                mem, spike_sum, spike = checkpoint(
                    self.single_step,
                    mem,
                    spike_sum,
                    i_ext,
                    edge_index,
                    alpha,
                    use_reentrant=False,
                )
            else:
                mem, spike_sum, spike = self.single_step(mem, spike_sum, i_ext, edge_index, alpha)

        spike = F.dropout(spike, p=self.hidden_dropout_p, training=self.training)
        logits = self.readout(spike)
        return F.log_softmax(logits, dim=1)
