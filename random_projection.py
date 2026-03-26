import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import numpy as np

# Random projection + layernorm (RP-LN)
class RPLNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(RPLNLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # lambda = 1 / sqrt(d')
        scale = 1.0 / math.sqrt(out_features)
        
        # W_RP ~ N(0, lambda^2)
        W_RP = torch.randn(out_features, in_features) * scale
        
        # W_RP is a buffer so it is not updated through gradient descent
        self.register_buffer('W_RP', W_RP)
        
        # LayerNorm without learnable affine parameters
        self.layer_norm = nn.LayerNorm(out_features, elementwise_affine=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x shape (batch_size, in_features)
        # W_RP * x
        projected = F.linear(x, self.W_RP)
        
        # ReLU(LayerNorm(W_RP * x))
        z = self.relu(self.layer_norm(projected))
        return z

# Residual random projection (ResRP)
class ResRPLayer(nn.Module):
    def __init__(self, in_features, out_features, init_alpha=0.1):
        super(ResRPLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # 1. Random Projection (Frozen)
        scale = 1.0 / math.sqrt(out_features)
        W_RP = torch.randn(out_features, in_features) * scale
        self.register_buffer('W_RP', W_RP)
        
        # 2. Skip Connection (Learnable)
        # If input and output dimensions are different, use a 1x1 linear layer (no bias) to match dimensions
        if in_features == out_features:
            self.W_skip = nn.Identity()
        else:
            self.W_skip = nn.Linear(in_features, out_features, bias=False)
            
        # 3. Mixing parameter (Learnable Alpha)
        # Initialize alpha = sigmoid(theta). To get alpha = init_alpha (e.g., 0.1), calculate theta:
        # theta = ln(alpha / (1 - alpha))
        init_theta = math.log(init_alpha / (1.0 - init_alpha))
        self.theta = nn.Parameter(torch.tensor([init_theta], dtype=torch.float32))
        
        # 4. Normalization and non-linearity
        self.layer_norm = nn.LayerNorm(out_features, elementwise_affine=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        # Calculate Random Projection branch
        rp_out = F.linear(x, self.W_RP)
        
        # Calculate Skip Connection branch
        skip_out = self.W_skip(x)
        
        # Calculate mixing parameter alpha through sigmoid function to ensure alpha is always in (0, 1)
        alpha = torch.sigmoid(self.theta)
        
        # Residual blend
        blended = alpha * rp_out + (1.0 - alpha) * skip_out
        
        # Pass through LayerNorm and ReLU
        z = self.relu(self.layer_norm(blended))
        return z