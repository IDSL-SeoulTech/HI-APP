import torch
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
import itertools
import math
from typing import Optional, Union
import json
import numdifftools as nd
from scipy import special
import os


class ApproxExp2LUT(nn.Module):
    def __init__(self,
                 i_bits=5,
                 f_bits=11,
                 lut_index_bits=8):
        
        super().__init__()

        self.i_bits = i_bits
        self.f_bits = f_bits
        self.lut_index_bits = lut_index_bits
        self.alpha_bits = f_bits - lut_index_bits

        self.q_format_bits = 15
        q_scale = 2.0**self.q_format_bits

        num_lut_entries = 1 << self.lut_index_bits
        
        indices_float = torch.linspace(0, 1, num_lut_entries + 1)
        
        table_int = torch.round(torch.pow(2, indices_float) * q_scale)

        self.table = table_int.long().to('cuda')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        quant_scale = 2.0**self.f_bits
        x_quant = torch.round(x * quant_scale)
        
        i_part = torch.floor(x_quant / quant_scale)
        f_part_int = x_quant.long() % quant_scale

        alpha_scale = 1 << self.alpha_bits
        idx0 = f_part_int // alpha_scale
        alpha = f_part_int % alpha_scale
        
        v0 = self.table[idx0.to(torch.int)].to('cuda')
        v1 = self.table[idx0.to(torch.int) + 1].to('cuda')
        
        dv = v1 - v0
        prod = dv * alpha
        step = torch.div(prod, alpha_scale, rounding_mode='floor')
        frac_acc = v0 + step
        
        frac_q_int = torch.clamp(frac_acc, 0, (1 << 16) - 1)
        
        shift_amount = i_part.long()
        is_pos_shift = shift_amount >= 0
        abs_shift = torch.abs(shift_amount)
        
        shifted_pos = frac_q_int.to(torch.int) << abs_shift
        shifted_neg = frac_q_int.to(torch.int) >> abs_shift
        
        result_int = torch.where(is_pos_shift, shifted_pos, shifted_neg)
        
        final_scale = 2.0**self.q_format_bits
        return result_int.float() / final_scale


class IntLayerNorm(nn.LayerNorm):
    
    def __init__(self,normalized_shape):
        super(IntLayerNorm, self).__init__(normalized_shape)
        self.quant = False
        if isinstance(normalized_shape, int):
            d = normalized_shape
        else:
            d = normalized_shape[-1] 
        self.d = d 
        self.frac_bits = 7
        self.FP_S = 1 << self.frac_bits

        self.mean_group_count = 64

        self.inv_d_powers = self.decompose_inv_d_to_pot(d)
        self.inv_powers_per_group = self.decompose_inv_d_to_pot(d // self.mean_group_count)
        self.exp2_lut = ApproxExp2LUT()
    def convert_quant(self):
        self.quant = True
    
    def decompose_inv_d_to_pot(self,d, max_terms=4,tol=1e-8):
        target = 1 / d
        log2_inv = math.log2(target)
       

        if abs(log2_inv - round(log2_inv)) < tol:
            return [round(log2_inv)]

        shifts = []
        for _ in range(max_terms):
            if target <= 0:
                break
            exp = math.ceil(-math.log2(target)) 
            pot = 2 ** -exp
            shifts.append(-exp)  
            target -= pot
            
        return shifts

    def calc_mean_grouped_manner(self,x):
        
       
        m = self.d // self.mean_group_count

        x_grouped = x.view(*x.shape[:-1], self.mean_group_count, m)

        sum_chunks = x_grouped.sum(dim=-1, keepdim=True).to(torch.int32)

        mean_chunks = 0.0
        for shift in self.inv_powers_per_group:
            mean_chunks += sum_chunks * (2 ** shift)     
        

        mean = mean_chunks.sum(dim=-2, keepdim=True) * (1 / self.mean_group_count)
        mean = mean.squeeze(-2)                                        
        return mean
       

    def forward(self, x, scaling_factor=None):
        if self.quant :
          
            x = torch.round(x * self.FP_S)
            d = x.shape[-1]
            sum_x = x.sum(dim=-1, keepdim=True).to(torch.int32)            
  
            mean = self.calc_mean_grouped_manner(x)        
            
            x_centered = (x - mean)     
            sum_sq = ((x_centered) ** 2).sum(dim=-1, keepdim=True)
            sum_sq = sum_sq 
            var = 0
            for shift in self.inv_d_powers:
                var += sum_sq * (2 ** shift)

          
            if not isinstance(var, torch.Tensor):
                var = torch.as_tensor(var, dtype=torch.float32, device=sum_sq.device)

            log2_var = torch.log2(var)
            k_float = torch.floor(log2_var)    
            k = k_float.to(torch.int64)                     
            k = k - 2*self.frac_bits
            
            e = torch.div(k, 2, rounding_mode='floor')     
            o = (k - (e << 1)).to(x.dtype)                 

            
            scale_even = torch.pow(torch.tensor(2.0, dtype=x.dtype, device=x.device), -(e+self.frac_bits).to(x.dtype))
            x_norm = (x_centered * scale_even)

          
            var_s = var / (self.FP_S * self.FP_S)   

            r = torch.ldexp(var_s, (-k).to(torch.int32))
            r = torch.clamp(r, 1.0, 2.0 - torch.finfo(r.dtype).eps)

            INV_LN2 = 1.4426950408889634
            f = (r - 1.0) * torch.round(torch.tensor(INV_LN2 * self.FP_S))
            f = f / self.FP_S
            f = torch.clamp(f, 0.0, 1.0 - torch.finfo(f.dtype).eps)

            weight_fused_param = self.exp2_lut(-0.5*(f+o))
            weight_fused = torch.round((self.weight * weight_fused_param) * self.FP_S)

        
            out = (x_norm.to(self.weight.dtype) * weight_fused) + torch.round(self.bias * self.FP_S)
            out = out / self.FP_S
            return out.half()
   
        else : 
            weight = self.weight.to(x.dtype)
            bias = self.bias.to(x.dtype)
            return F.layer_norm(x, self.normalized_shape, weight, bias, self.eps) 


