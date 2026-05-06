import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax

try:
    from torch_scatter import scatter
except (ImportError, OSError):
    def scatter(src, index, dim=0, dim_size=None, reduce="sum"):
        if dim < 0:
            dim = src.dim() + dim
        if dim != 0:
            src = src.transpose(0, dim)
            out = scatter(src, index, dim=0, dim_size=dim_size, reduce=reduce)
            return out.transpose(0, dim)

        if dim_size is None:
            dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0

        if index.dim() < src.dim():
            expand_shape = [1] * src.dim()
            expand_shape[0] = index.size(0)
            index = index.view(*expand_shape).expand_as(src)

        out_shape = list(src.shape)
        out_shape[0] = dim_size
        out = src.new_zeros(out_shape)
        out.scatter_add_(0, index, src)

        if reduce == "sum":
            return out
        if reduce == "mean":
            count = src.new_zeros(out_shape)
            count.scatter_add_(0, index, torch.ones_like(src))
            return out / count.clamp_min_(1)
        raise ValueError(f"Unsupported reduce mode without torch_scatter: {reduce}")


class SurrogateGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, alpha):
        ctx.save_for_backward(input)
        ctx.alpha = alpha
        return (input > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        surrogate_grad = ctx.alpha / (2 * (1 + torch.abs(ctx.alpha * input)).pow(2))
        return grad_output * surrogate_grad, None


spike_fn = SurrogateGrad.apply


def soft_spike_fn(input, alpha):
    return torch.sigmoid(alpha * input)


def apply_spike_fn(input, alpha, forward_threshold="hard"):
    if forward_threshold == "soft":
        return soft_spike_fn(input, alpha)
    return spike_fn(input, alpha)


class StrictEnergyAttention(nn.Module):
    def __init__(self, channels, use_I2=True):
        super().__init__()
        self.W = nn.Linear(channels, channels, bias=False)
        self.scale = 1.0 / math.sqrt(channels)
        self.use_I2 = use_I2

    def forward(self, spike, edge_index):
        h = self.W(spike)
        row, col = edge_index

        sim = (h[row] * h[col]).sum(dim=-1) * self.scale
        alpha = softmax(sim, row, num_nodes=h.size(0))

        msg_forward = alpha.unsqueeze(-1) * h[col]
        i_forward = scatter(msg_forward, row, dim=0, dim_size=h.size(0), reduce="sum")

        msg_backward = alpha.unsqueeze(-1) * h[row]
        i_backward = scatter(msg_backward, col, dim=0, dim_size=h.size(0), reduce="sum")

        i_1 = F.linear(i_forward, self.W.weight.t())
        if self.use_I2:
            i_2 = F.linear(i_backward, self.W.weight.t())
            return i_1 + i_2
        return i_1


class StrictSpikingHopfield(nn.Module):
    def __init__(self, channels, hidden_channels, forward_threshold="hard", use_hidden_spike=True):
        super().__init__()
        self.W_HN = nn.Linear(channels, hidden_channels, bias=False)
        self.v_th_hidden = nn.Parameter(torch.tensor(1.0))
        self.forward_threshold = forward_threshold
        self.use_hidden_spike = bool(use_hidden_spike)

    def forward(self, spike, alpha):
        mem_hidden = self.W_HN(spike)
        if self.use_hidden_spike:
            hidden_state = apply_spike_fn(
                mem_hidden - self.v_th_hidden,
                alpha,
                forward_threshold=self.forward_threshold,
            )
        else:
            hidden_state = mem_hidden
        return F.linear(hidden_state, self.W_HN.weight.t())
