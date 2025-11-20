import torch
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
import itertools
import math
from typing import Optional, Union
import json
# GCA-LUT We use this function 
class IntMAX(nn.Module):
    
    def __init__(self, quant: bool = False, n_entry: int = 8, eps: float = 1e-8):
        super().__init__()
        self.quant = bool(quant)
        self.n_entry = int(max(2, n_entry))
        self.eps = float(eps)

        self.exp_lo, self.exp_hi = -8.0, 0.0
        self.register_buffer("exp_k", None, persistent=False)
        self.register_buffer("exp_b", None, persistent=False)
        self.register_buffer("exp_bp", None, persistent=False)
        self._build_uniform_pwl_exp()

        self.recip_lo, self.recip_hi = 0.5, 4.0
        self.register_buffer("rec_k", None, persistent=False)
        self.register_buffer("rec_b", None, persistent=False)
        self.register_buffer("rec_bp", None, persistent=False)
        self._build_uniform_pwl_recip()

    def convert_quant(self):
        self.quant = True

    @torch.no_grad()
    def _build_uniform_pwl(self, f, lo, hi, n):
        bp = torch.linspace(lo, hi, steps=n+1)  
        x0 = bp[:-1]
        x1 = bp[1:]
        y0 = f(x0)
        y1 = f(x1)
        k = (y1 - y0) / (x1 - x0)
        b = y0 - k * x0
        return k, b, bp

    def _build_uniform_pwl_exp(self):
        def f(x): return torch.exp(x)
        k, b, bp = self._build_uniform_pwl(f, self.exp_lo, self.exp_hi, self.n_entry)
        self.exp_k = k
        self.exp_b = b
        self.exp_bp = bp

    def _build_uniform_pwl_recip(self):
        def f(x): return 1.0 / x
        k, b, bp = self._build_uniform_pwl(f, self.recip_lo, self.recip_hi, self.n_entry)
        self.rec_k = k
        self.rec_b = b
        self.rec_bp = bp

    def _pwl_eval(self, x, k, b, bp, lo, hi):
        n = k.numel()
        step = (hi - lo) / n
        idx = torch.clamp(((x - lo) / step).floor().long(), 0, n - 1)
        y = k[idx] * x + b[idx]
        return y

    def _recip_mris(self, y):
       
        y = torch.clamp(y, min=self.eps)

        in_ir = (y >= self.recip_lo) & (y < self.recip_hi)
        out = torch.zeros_like(y)

    
        if in_ir.any():
            yy = y[in_ir]
            out[in_ir] = self._pwl_eval(yy, self.rec_k, self.rec_b, self.rec_bp,
                                        self.recip_lo, self.recip_hi)

        sr0 = (y >= 4.0) & (y < 32.0)
        if sr0.any():
            yy = y[sr0] * (2.0 ** -3)
            inv = self._pwl_eval(yy, self.rec_k, self.rec_b, self.rec_bp,
                                 self.recip_lo, self.recip_hi)
            out[sr0] = inv * (2.0 ** -3)

        sr1 = (y >= 32.0) & (y < 256.0)
        if sr1.any():
            yy = y[sr1] * (2.0 ** -6)
            inv = self._pwl_eval(yy, self.rec_k, self.rec_b, self.rec_bp,
                                 self.recip_lo, self.recip_hi)
            out[sr1] = inv * (2.0 ** -6)

        sr2 = (y >= 256.0)
        if sr2.any():
            yy = y[sr2] * (2.0 ** -6)
            inv = self._pwl_eval(yy, self.rec_k, self.rec_b, self.rec_bp,
                                 self.recip_lo, self.recip_hi)
            out[sr2] = inv * (2.0 ** -6)

        return out

    def int_softmax(self, x: torch.Tensor):
        x_max, _ = x.max(dim=-1, keepdim=True)
        z = x - x_max
        z = torch.clamp(z, min=self.exp_lo, max=self.exp_hi)
        exp_hat = self._pwl_eval(z, self.exp_k, self.exp_b, self.exp_bp,
                                 self.exp_lo, self.exp_hi)

        s = torch.clamp(exp_hat.sum(dim=-1, keepdim=True), min=self.eps)
        inv_s = self._recip_mris(s)
        return (exp_hat * inv_s).half()

    def forward(self, x, scale=None):
        if self.quant:
            return self.int_softmax(x)
        else:
            return F.softmax(x, dim=-1)

