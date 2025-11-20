import torch
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
import itertools
import math
from typing import Optional, Union
import json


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

        
class PoT_GELU(nn.Module):

    def __init__(self):
        super().__init__()

    
        self.coeffs = torch.tensor([
            [-2.4308,0.0831],
            [-2.3052,0.3438],
            [-1.7528,0.9052],
            [-0.7144,0.9138],
            [-0.1502,0.3438],
            [-0.0246,0.0831],
        ])
        self.Threshold = 3.3
        N = 6
        

        x_min, x_max = -self.Threshold, self.Threshold
        edges = np.linspace(x_min, x_max, N + 1)
        self.segments = [(edges[i], edges[i + 1]) for i in range(N)]

        self.gelu_scale = None
        self.gelu_scale_pc = []
        self.gelu_scale_pc_fixed = []
       
       
        self.num_pc = len(self.segments)
        self.quant = False
        self.gelu_scale_pc = []
        self.gelu_scale_pot_signed_exponents=[]

        self.coeff_make = False
        self.frac_bits = 16
        self.FP_S = 1 << self.frac_bits

        self.pow_lut = ApproxExp2LUT()
    def convert_quant(self):
        self.quant = True


    def decompose_tensor_to_pot(self,tensor, max_terms=4):
        
        approx_vals = []

        for val in tensor.view(-1):
            val_item = val.item()
            remaining = abs(val_item)
            sign = 1 if val_item >= 0 else -1
            terms = []
            total = 0.0

            for _ in range(max_terms):
                if remaining <= 0:
                    break
                exp = int(torch.floor(torch.log2(torch.tensor(remaining) + 1e-6)).item())
                pot = 2 ** exp
                if pot > remaining:
                    exp -= 1
                    pot = 2 ** exp
                if exp < -8:
                    exp = -8
                    pot = 2 ** exp
                total += sign * pot
                remaining -= pot
            approx_vals.append(total)

        return torch.tensor(approx_vals, dtype=tensor.dtype, device=tensor.device).reshape(tensor.shape)

    def make_approx_param(self,scale):

        for i in range(self.num_pc):
            coeff_scalar = self.coeffs[i][0]
            scaled_val = scale * coeff_scalar  
           
            approxed_scaled_val=self.decompose_tensor_to_pot(scaled_val)
            self.gelu_scale_pc.append(approxed_scaled_val)
            error = torch.mean(torch.abs(scaled_val-approxed_scaled_val))


        return 


    def approx_gelu(self,x_q,scale):
       
        gelu_approxed = torch.zeros_like(x_q)
        x_dq = x_q * scale

        for i in range(self.num_pc):
           
            if i == self.num_pc - 1:
                mask = ((x_q >= torch.round(self.segments[i][0]/scale)) & (x_q <= torch.round(self.segments[i][1]/scale)))
            else:
                mask = ((x_q >= torch.round(self.segments[i][0]/scale)) & (x_q < torch.round(self.segments[i][1]/scale)))

            exponent_val = -(x_q * self.gelu_scale_pc[i])
            x_term = self.pow_lut(exponent_val)
            
            gelu_approxed = torch.where(
                mask,
                (torch.pow(2,(-self.coeffs[i][1])) * scale) * x_term * x_q,
                gelu_approxed
            )

        gelu_approxed = torch.where(
            x_q > torch.round(self.Threshold / scale),
            x_q * scale, ## bypass
            gelu_approxed
        )

        gelu_approxed = torch.where(
            x_q <= torch.round(-self.Threshold / scale),
            torch.zeros_like(x_q), ## cutoff 
            gelu_approxed
        )
 
        return gelu_approxed.half()
            
    def forward(self,x,scale):
        if self.quant :
            if self.coeff_make : 
                self.make_approx_param(scale)
                return x * scale
            else : 
                x = self.approx_gelu(x,scale)
            return x 
        else : 
            x = x * scale
            x = x * torch.sigmoid(1.702*x)
            return x




