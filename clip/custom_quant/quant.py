#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2024 Apple Inc. All Rights Reserved.
#
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

import decimal
import math
import time
import logging
import numpy as np
from typing import Optional, Tuple

# Copyright (c) MEGVII Inc. and its affiliates. All Rights Reserved.
import torch
import torch.nn as nn
from torch.autograd import Function
from torch.nn import functional as F
from torch import Tensor
from .bit_type import BIT_TYPE_DICT

import matplotlib.pyplot as plt
import os 
from .activation import *
from .softmax import *
from .layernorm import *

class QLinear(nn.Linear):

    def __init__(self,
                 in_features,
                 out_features,
                 bias=True,
                 quant=False,
                 calibrate=False,
                 qat = False,
                 last_calibrate=False,
                 bit_type=BIT_TYPE_DICT['int8'],
                 calibration_mode='channel_wise',
                 observer_str='minmax',
                 quantizer_str='uniform'):
        super(QLinear, self).__init__(in_features, out_features, bias)
        
        self.quant = quant
        self.calibrate = calibrate
        self.last_calibrate = last_calibrate
        self.bit_type = bit_type
        self.bits = self.bit_type.bits
        self.calibration_mode = calibration_mode
        self.observer_str = observer_str
        self.quantizer_str = quantizer_str

        self.module_type = 'linear_weight'
       
        self.qat = qat
        self.q_weight= None
        self.nbit = self.bits
        self.scale = None

    def convert_quant(self):
        self.quant = True

    def weight_quant(self,weight):
        Out_F, In_F = self.weight.shape  # (out_features, in_features)

        w_max = self.weight.abs().max(dim=1, keepdim=True)[0]  # shape: (Out_F, 1)

        scale = w_max / ((float(pow(2, self.nbit-1) - 1 - (-pow(2, self.nbit-1))) / 2))

        q_weight = torch.round(self.weight / scale)

        qmin = - (2 ** (self.nbit-1))
        qmax = (2 ** (self.nbit-1)) - 1
        q_weight = torch.clamp(q_weight, qmin, qmax)
        q_weight = q_weight * scale
        self.scale = scale
        self.q_weight = q_weight

        return q_weight
    

    def forward(self, x, fused_scale_factor=None):
        if not self.quant:
            return F.linear(x, self.weight, self.bias)
        else :
            if(self.q_weight is None):
                q_weight = self.weight_quant(self.weight)
                self.q_weight = q_weight
            else :  
                q_weight = self.q_weight
            y =  F.linear(x, q_weight, self.bias)
        return y

    def __repr__(self):
        return f'QLinear (in_channels={self.in_features}, out_channels={self.out_features},bit={self.bit_type.bits}, signed={self.bit_type.signed}, Act Bit={self.nbit})'



def get_reshape_range(inputs):
        
    if len(inputs.shape) == 2:
        range_shape = (1, -1)
    elif len(inputs.shape) == 3:
        range_shape = (1, 1, -1)
    elif len(inputs.shape) == 4:
        range_shape = (1, -1, 1, 1)
    else:
        raise NotImplementedError
        
    return range_shape


class QAct(nn.Module):

    def __init__(self,
                 quant=False,
                 calibrate=False,
                 last_calibrate=False,
                 olc_calibrate=False,
                 bit_type=BIT_TYPE_DICT['int8'],
                 calibration_mode='layer_wise',
                 observer_str='minmax',
                 quantizer_str='uniform',
                 qat = False,
                 FC2=False):
        super(QAct, self).__init__()
        self.FC2=FC2

        self.quant = quant
        self.calibrate = calibrate
        self.last_calibrate = last_calibrate
        self.olc_calibrate = olc_calibrate
        self.bit_type = bit_type
        self.calibration_mode = calibration_mode
        self.observer_str = observer_str
        self.quantizer_str = quantizer_str
        self.qat = qat
        self.nbit = self.bit_type.bits
        self.module_type = 'activation'
        self.qmin = - (2 ** (self.nbit - 1))
        self.qmax = (2 ** (self.nbit - 1)) - 1
        self.scaling_factor = None
        self.cal_min = None
        self.cal_max = None

    def convert_quant(self):
        self.quant = True

    def off_quant(self):
        self.quant = False

  
    def calc_sf_token_wise_quant(self, x):
        
        current_max = x.abs().max(dim=-1, keepdim=True)[0]
        if self.calibrate : 
            if self.cal_max is None :
                self.cal_max = current_max.clone()
            else:
                self.cal_max = torch.maximum(self.cal_max, current_max)
            scale = self.cal_max / (float(self.qmax - self.qmin) / 2)
        else : 
            scale = current_max / (float(self.qmax - self.qmin) / 2)

        return scale

    def act_quant(self,x,scale):
        x_int = torch.clamp(torch.round(x / scale), self.qmin, self.qmax)
        return x_int

    def act_dequant(self,x_int):
        scale = self.act_scaling_factor
        return x_int * scale

    def forward(self, x):        
        if not self.quant:
            if self.calibrate : 
                scale = self.calc_sf_token_wise_quant(x)
                self.scaling_factor = scale
            return x , 1
        else:
            if self.scaling_factor is not None: 
                x_q = self.act_quant(x,self.scaling_factor)
            else : 
                scale = self.calc_sf_token_wise_quant(x)
                self.scaling_factor = scale
                x_q = self.act_quant(x,scale)
            return x_q , self.scaling_factor
    def __repr__(self):
        return f'QACT (bit={self.bit_type.bits}, signed={self.bit_type.signed}, bit = {self.nbit})'


            
class QMultiheadAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        add_bias_kv: bool = False,
        add_zero_attn: bool = False,
        kdim: Optional[int] = None,
        vdim: Optional[int] = None,
        batch_first: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.kdim = kdim if kdim is not None else embed_dim
        self.vdim = vdim if vdim is not None else embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.batch_first = batch_first
        self.head_dim = embed_dim // num_heads

        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim, device=device, dtype=dtype))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim, device=device, dtype=dtype)) if bias else None

        self.out_proj = QLinear(embed_dim, embed_dim, bias=bias)

        if add_bias_kv:
            self.bias_k = nn.Parameter(torch.empty(1, 1, embed_dim, device=device, dtype=dtype))
            self.bias_v = nn.Parameter(torch.empty(1, 1, embed_dim, device=device, dtype=dtype))
        else:
            self.bias_k = self.bias_v = None

        self.add_zero_attn = add_zero_attn
        self._reset_parameters()

        self.qact_in = QAct()
        self.qact_q = QAct()
        self.qact_k = QAct()
        self.qact_v = QAct()
        self.qact_attn = QAct()
        self.qact_attn_v = QAct()
        self.qact_out = QAct()
        self.IntMAX = IntMAX()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.in_proj_weight)
        if self.in_proj_bias is not None:
            nn.init.constant_(self.in_proj_bias, 0.0)
            nn.init.constant_(self.out_proj.bias, 0.0)
        if self.bias_k is not None:
            nn.init.xavier_normal_(self.bias_k)
        if self.bias_v is not None:
            nn.init.xavier_normal_(self.bias_v)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = True,
        attn_mask: Optional[Tensor] = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        if self.batch_first:
            query, key, value = [x.transpose(0, 1) for x in (query, key, value)]

        tgt_len, bsz, embed_dim = query.size()
        head_dim = self.head_dim
        num_heads = self.num_heads
        query , sf  = self.qact_in(query)
        query = query * sf
        # Linear projection
        #qkv = F.linear(query, self.in_proj_weight, self.in_proj_bias)

        qkv = F.linear(query, self.in_proj_weight.to(query.dtype),
                      self.in_proj_bias.to(query.dtype) if self.in_proj_bias is not None else None)
        q, k, v = qkv.chunk(3, dim=-1)
        (q, q_sf), (k ,k_sf) ,(v, v_sf) = self.qact_q(q),self.qact_k(k),self.qact_v(v)
        q, k , v = q * q_sf, k * k_sf, v * v_sf
        # Reshape: (L, B, C) → (B, num_heads, L, head_dim)
        def shape(x):
            return x.contiguous().view(tgt_len, bsz, num_heads, head_dim).transpose(0, 1).transpose(1, 2)

        q = shape(q)
        k = shape(k)
        v = shape(v)

        # Attention scores
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)
    

        if attn_mask is not None:
            attn_scores += attn_mask.unsqueeze(0).unsqueeze(0)

        if key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),
                float('-inf'),
            )
        # Atten Score Quant
        attn_scores, sf  = self.qact_attn(attn_scores)
        attn_scores  = attn_scores  * sf

        # attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.IntMAX(attn_scores,sf)
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)

        # Weighted sum
        attn_output = torch.matmul(attn_weights, v)  # (B, num_heads, L, head_dim)
        attn_output, sf = self.qact_attn_v(attn_output)
        attn_output = attn_output  * sf 
        # Merge heads
        attn_output = attn_output.transpose(1, 2).reshape(bsz, tgt_len, embed_dim).transpose(0, 1)

        # Final projection
        attn_output = self.out_proj(attn_output)
        attn_output , sf = self.qact_out(attn_output)
        attn_output = attn_output  * sf
        
        if need_weights:
            if average_attn_weights:
                attn_weights = attn_weights.mean(dim=1)  # average over heads
            else:
                attn_weights = attn_weights
            return attn_output, attn_weights
        else:
            return attn_output, None
