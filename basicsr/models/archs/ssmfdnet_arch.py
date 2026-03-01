import math
import numbers
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

# -----------------------------------------------------------------------------
# Optional dependency: selective_scan (Mamba SSM)
# -----------------------------------------------------------------------------
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as SELECTIVE_SCAN
except Exception:
    SELECTIVE_SCAN = None  # If None, CGSSM will raise a clear ImportError at runtime.

# -----------------------------------------------------------------------------
# reshape helpers
# -----------------------------------------------------------------------------
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

# -----------------------------------------------------------------------------
# LayerNorm (two variants) 
# -----------------------------------------------------------------------------
class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type='WithBias'):
        super().__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):  # x: (B,C,H,W)
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

class ECAFuse(nn.Module):
    def __init__(self, channels, k_size=5):
        super().__init__()
        self.channels = channels
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        y = self.avg(x)
        y = y.reshape(b, c)          
        y = y.unsqueeze(1)            
        y = self.conv(y)
        y = self.sig(y).reshape(b, c, 1, 1)
        return x * y

# -----------------------------------------------------------------------------
# FSF: Frequency-Selective Filter 
# -----------------------------------------------------------------------------
class FSF(nn.Module):
    """
    Frequency-Selective Filter (FSF)
    - Three radial frequency bands with soft boundaries
    - Optional noise-aware suppression with warm-up
    - Energy stabilization 
    - Spatial modulation before residual output
    """
    def __init__(self, channels, factor=4, noise_aware=True, warmup_steps=1000, gamma_max=0.3):
        super().__init__()
        self.channels = channels
        self.groups = factor
        self.noise_aware = noise_aware
        self.warmup_steps = warmup_steps
        self.gamma_max = gamma_max
        self.register_buffer('_step', torch.zeros(1))

        # Optional noise estimator
        if noise_aware:
            self.noise_estimator = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, channels // 16, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels // 16, 3, 1), 
                nn.Sigmoid(),
            )
        # channel mixer
        self.channel_mixer = nn.Sequential(
            nn.Conv2d(channels, channels, 1, groups=factor),
            nn.GroupNorm(factor, channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
        )

        # Frequency-band gating 
        self.freq_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 3, 1),
            nn.Softmax(dim=1),
        )

        # Residual scaling with upper bound
        self.output_scale_raw = nn.Parameter(torch.tensor(0.0))
        self._radial_mask_cache = {}

    def _get_radial_masks(self, H, W, device):
        key = (H, W, device.type, device.index)
        if key not in self._radial_mask_cache:
            freq_h, freq_w = H, W // 2 + 1  
            fy = torch.fft.fftfreq(H, device=device)[:freq_h]
            fx = torch.fft.fftfreq(W, device=device)[:freq_w]
            fy_grid, fx_grid = torch.meshgrid(fy, fx, indexing='ij')
            radial_freq = torch.sqrt(fy_grid ** 2 + fx_grid ** 2)

            # Soft-band masks
            low_mask  = torch.sigmoid(50 * (0.15 - radial_freq))
            mid_mask  = torch.sigmoid(50 * (radial_freq - 0.1)) * torch.sigmoid(50 * (0.35 - radial_freq))
            high_mask = torch.sigmoid(50 * (radial_freq - 0.3))

            total = low_mask + mid_mask + high_mask + 1e-6
            low_mask, mid_mask, high_mask = low_mask / total, mid_mask / total, high_mask / total
            self._radial_mask_cache[key] = (low_mask, mid_mask, high_mask)
        return self._radial_mask_cache[key]

    def _get_warmup_factor(self):
        if self.training:
            warmup = torch.clamp(self._step / self.warmup_steps, 0, 1)
            self._step += 1
        else:
            warmup = torch.tensor(1.0, device=self._step.device)
        return warmup

    def forward(self, x, return_residual=True):  
        b, c, h, w = x.size()
        identity = x

        # FFT decomposition
        x_fft = torch.fft.rfft2(x, dim=(-2, -1), norm='ortho')
        x_amp = torch.abs(x_fft)
        x_phase = torch.angle(x_fft)
        original_energy = x_amp.sum(dim=(-2, -1), keepdim=True)

        # Build band masks
        low_mask, mid_mask, high_mask = self._get_radial_masks(h, w, x.device)
        low_mask  = low_mask.unsqueeze(0).unsqueeze(0).expand(b, c, -1, -1)
        mid_mask  = mid_mask.unsqueeze(0).unsqueeze(0).expand(b, c, -1, -1)
        high_mask = high_mask.unsqueeze(0).unsqueeze(0).expand(b, c, -1, -1)

        low_amp  = x_amp * low_mask
        mid_amp  = x_amp * mid_mask
        high_amp = x_amp * high_mask

        # Channel mixing in frequency magnitude space
        amp_mixed = self.channel_mixer(x_amp)

        # Optional noise-aware attenuation
        if self.noise_aware and hasattr(self, 'noise_estimator'):
            warm = self._get_warmup_factor()
            noise_levels = self.noise_estimator(x) * warm  
            freq_h, freq_w = x_fft.shape[-2:]
            def _w(i):
                return noise_levels[:, i:i+1].expand(-1, -1, freq_h, freq_w)
            low_amp  = low_amp  * (1.0 - 0.3 * _w(0))
            mid_amp  = mid_amp  * (1.0 - 0.5 * _w(1))
            high_amp = high_amp  * (1.0 - 0.8 * _w(2))

        # Band gates
        gates = self.freq_gate(x)  
        freq_h, freq_w = x_fft.shape[-2:]
        g_low  = gates[:, 0:1].expand(-1, -1, freq_h, freq_w)
        g_mid  = gates[:, 1:2].expand(-1, -1, freq_h, freq_w)
        g_high = gates[:, 2:3].expand(-1, -1, freq_h, freq_w)

        x_amp_new = (low_amp * g_low + mid_amp * g_mid + high_amp * g_high) * 0.5 + amp_mixed * 0.5
        x_amp_new = x_amp_new.clamp(min=1e-6)

        # Energy stabilization
        current_energy = x_amp_new.sum(dim=(-2, -1), keepdim=True)
        energy_scale = (original_energy / (current_energy + 1e-6)).detach().clamp(0.5, 2.0)
        x_amp_new = x_amp_new * energy_scale

        # Spatial modulation
        h_pool = x.mean(dim=3, keepdim=True).sigmoid()
        w_pool = x.mean(dim=2, keepdim=True).sigmoid()
        spatial_att = h_pool * w_pool

        # Inverse FFT
        x_fft_new = x_amp_new * torch.exp(1j * x_phase)
        x_spatial = torch.fft.irfft2(x_fft_new, s=(h, w), dim=(-2, -1), norm='ortho')

        # Residual scaling with upper bound
        gamma = torch.sigmoid(self.output_scale_raw) * self.gamma_max
        residual = x_spatial * spatial_att * gamma
        return residual if return_residual else identity + residual

# -----------------------------------------------------------------------------
# CGSSM: Content-Guided State Space Module
# -----------------------------------------------------------------------------
class CGSSM(nn.Module):
    """
    Multi-scan SS2D (row/col forward & backward + Hilbert) with content-guided Top-k route selection.
    - Optional CADF: content-adaptive delta-t modulation
    """
    def __init__(
        self,
        d_model,
        d_state=12,
        d_conv=3,
        expand=2,
        dt_rank="auto",
        dt_min=1e-3,
        dt_max=1e-1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        dropout=0.0,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        max_dirs=3,                 
        select_policy="content",    
        **kwargs,
    ):
        super().__init__()
        if SELECTIVE_SCAN is None:
            raise ImportError("CGSSM 需要 mamba_ssm.selective_scan，请安装依赖。")
        factory_kwargs = {"device": device, "dtype": dtype}

        # Dimensions
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        # Input projection -> depthwise conv -> activation
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(self.d_inner, self.d_inner, groups=self.d_inner,
                                bias=conv_bias, kernel_size=d_conv, padding=(d_conv - 1) // 2, **factory_kwargs)
        self.act = nn.GELU()

        # Shared projection parameters
        self.x_proj = nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs)
        self.dt_proj = self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init,
                                    dt_min, dt_max, dt_init_floor, **factory_kwargs)

        # State parameters A, D
        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=1, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=1, merge=True)

        # Output
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

        # Prior over 5 scan routes
        self.direction_weights = nn.Parameter(torch.ones(5, dtype=torch.float32))
        self._perm_cache = {}

        # content-adaptive delta-t
        self.use_cadf = True
        self.cadf_rho = 0.35
        self.cadf_alpha = 4.0

        # Sobel filters for CADF and content scoring (fixed)
        sx = torch.tensor([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]], dtype=torch.float32).view(1, 1, 3, 3) / 4.0
        sy = torch.tensor([[1., 2., 1.], [0., 0., 0.], [-1., -2., -1.]], dtype=torch.float32).view(1, 1, 3, 3) / 4.0
        self.register_buffer('cadf_sobel_x', sx)
        self.register_buffer('cadf_sobel_y', sy)

        # 1D smoothing kernel for delta-t modulation (fixed)
        k = 7
        self.cadf_smooth = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        with torch.no_grad():
            self.cadf_smooth.weight.fill_(1.0 / k)
        for p in self.cadf_smooth.parameters():
            p.requires_grad = False
 
        self.selective_scan = SELECTIVE_SCAN

        # Route selection
        self.max_dirs = int(max(1, min(5, max_dirs)))
        self.select_policy = str(select_policy)

    def _get_row_forward_perm(self, H: int, W: int, device):
        key = (H, W, "row_forward")
        if key not in self._perm_cache:
            idx = torch.arange(H * W, dtype=torch.long)
            inv = torch.arange(H * W, dtype=torch.long)
            self._perm_cache[key] = (idx, inv)
        perm, inv = self._perm_cache[key]
        return perm.to(device), inv.to(device)

    def _get_row_backward_perm(self, H: int, W: int, device):
        key = (H, W, "row_backward")
        if key not in self._perm_cache:
            idx = torch.empty(H * W, dtype=torch.long)
            pos = 0
            for r in range(H - 1, -1, -1):
                for c in range(W - 1, -1, -1):
                    idx[pos] = r * W + c
                    pos += 1
            inv = torch.empty_like(idx)
            inv[idx] = torch.arange(H * W, dtype=torch.long)
            self._perm_cache[key] = (idx, inv)
        perm, inv = self._perm_cache[key]
        return perm.to(device), inv.to(device)

    def _get_col_forward_perm(self, H: int, W: int, device):
        key = (H, W, "col_forward")
        if key not in self._perm_cache:
            idx = torch.empty(H * W, dtype=torch.long)
            pos = 0
            for c in range(W):
                for r in range(H):
                    idx[pos] = r * W + c
                    pos += 1
            inv = torch.empty_like(idx)
            inv[idx] = torch.arange(H * W, dtype=torch.long)
            self._perm_cache[key] = (idx, inv)
        perm, inv = self._perm_cache[key]
        return perm.to(device), inv.to(device)

    def _get_col_backward_perm(self, H: int, W: int, device):
        key = (H, W, "col_backward")
        if key not in self._perm_cache:
            idx = torch.empty(H * W, dtype=torch.long)
            pos = 0
            for c in range(W - 1, -1, -1):
                for r in range(H - 1, -1, -1):
                    idx[pos] = r * W + c
                    pos += 1
            inv = torch.empty_like(idx)
            inv[idx] = torch.arange(H * W, dtype=torch.long)
            self._perm_cache[key] = (idx, inv)
        perm, inv = self._perm_cache[key]
        return perm.to(device), inv.to(device)

    @staticmethod
    def _rot(s, x, y, rx, ry):
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        return x, y

    def _d2xy(self, n_pow: int, d: int):
        n = 1 << n_pow
        x = y = 0
        t = d
        s = 1
        while s < n:
            rx = 1 & (t // 2)
            ry = 1 & (t ^ rx)
            x, y = self._rot(s, x, y, rx, ry)
            x += s * rx
            y += s * ry
            t //= 4
            s *= 2
        return x, y

    def _get_hilbert_perm(self, H: int, W: int, device):
        key = (H, W, "hilbert")
        if key not in self._perm_cache:
            n_pow = int(math.ceil(math.log2(max(H, W)))) if max(H, W) > 1 else 0
            N = 1 << n_pow
            idxs = []
            for d in range(N * N):
                x, y = self._d2xy(n_pow, d)
                if x < W and y < H:
                    idxs.append(y * W + x)
                if len(idxs) == H * W:
                    break
            perm = torch.tensor(idxs, dtype=torch.long)
            inv = torch.empty_like(perm)
            inv[perm] = torch.arange(H * W, dtype=torch.long)
            self._perm_cache[key] = (perm, inv)
        perm, inv = self._perm_cache[key]
        return perm.to(device), inv.to(device)

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random",
                dt_min=1e-3, dt_max=1e-1, dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32, device=device), 'n -> d n', d=d_inner).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, 'd n -> r d n', r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, 'n1 -> r n1', r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def _content_scores(self, x_2d):
        B, C, H, W = x_2d.shape
        feat = x_2d.mean(dim=1, keepdim=True)  
        gx = F.conv2d(feat, self.cadf_sobel_x, padding=1).abs()
        gy = F.conv2d(feat, self.cadf_sobel_y, padding=1).abs()
        Ex = gx.mean(dim=(2, 3))  
        Ey = gy.mean(dim=(2, 3))  
        Ecurv = (gx.var(dim=(2, 3)) + gy.var(dim=(2, 3)))  
        scores = torch.cat([Ex, Ey, Ex, Ey, Ecurv], dim=1)  
        scores = scores / (scores.mean(dim=1, keepdim=True) + 1e-6)
        return scores.clamp(0.25, 4.0)

    def forward(self, x: torch.Tensor):  
        B, H, W, C = x.shape

        xz = self.in_proj(x)                
        x, z = xz.chunk(2, dim=-1)         
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))       
        L = H * W

        if self.use_cadf:
            feat1 = x.mean(dim=1, keepdim=True)
            gx = F.conv2d(feat1, self.cadf_sobel_x, padding=1)
            gy = F.conv2d(feat1, self.cadf_sobel_y, padding=1)
            mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
            mu = mag.mean(dim=(2, 3), keepdim=True)
            std = mag.std(dim=(2, 3), keepdim=True) + 1e-6
            s_norm = (mag - mu) / std
            gamma_map = 1.0 + self.cadf_rho * (1.0 - 2.0 * torch.sigmoid(self.cadf_alpha * s_norm))
            gamma_seq_base = gamma_map.view(B, 1, -1).to(x.dtype)  # (B,1,L)
        else:
            gamma_seq_base = None

        dev = x.device
        perm_row_f, inv_row_f = self._get_row_forward_perm(H, W, dev)
        perm_col_f, inv_col_f = self._get_col_forward_perm(H, W, dev)
        perm_row_b, inv_row_b = self._get_row_backward_perm(H, W, dev)
        perm_col_b, inv_col_b = self._get_col_backward_perm(H, W, dev)
        perm_hil,   inv_hil   = self._get_hilbert_perm(H, W, dev)

        perms = [perm_row_f, perm_col_f, perm_row_b, perm_col_b, perm_hil]
        invs  = [inv_row_f, inv_col_f, inv_row_b, inv_col_b, inv_hil]

        prior = F.softmax(self.direction_weights, dim=0)  
        if self.select_policy == "content":
            s = self._content_scores(x).mean(0)                
            logits = torch.log(prior + 1e-12) + torch.log(s + 1e-6)
        else:
            logits = torch.log(prior + 1e-12)

        k = int(min(self.max_dirs, 5))
        top_idx = torch.topk(logits, k, dim=0).indices         
        w_sel = F.softmax(logits.index_select(0, top_idx), dim=0).view(1, k, 1, 1)

        Wxp = self.x_proj.weight      
        Wdt = self.dt_proj.weight    
        As_base = -torch.exp(self.A_logs.float())  
        Ds_base = self.Ds.float()                 
        dt_bias = self.dt_proj.bias.float()        

        x_flat = x.reshape(B, self.d_inner, L)                     
        xs_sel = torch.stack([x_flat.index_select(-1, perms[i]) for i in top_idx.tolist()], dim=1)  

        x_dbl = torch.einsum('b k d l, c d -> b k c l', xs_sel, Wxp)  
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)         
        dts = torch.einsum('b k r l, d r -> b k d l', dts, Wdt)     

        if self.use_cadf:
            gamma_stack = torch.stack(
                [gamma_seq_base.index_select(dim=-1, index=perms[i]) for i in top_idx.tolist()], dim=1
            )  
            g = self.cadf_smooth(gamma_stack.view(B * k, 1, L)).view(B, k, 1, L)
            g = g.clamp(1.0 - self.cadf_rho, 1.0 + self.cadf_rho)
            dts = dts * g

        xs_cat  = xs_sel.reshape(B, k * self.d_inner, L)       
        dts_cat = dts.reshape(B,   k * self.d_inner, L)
        Bs_cat  = Bs                                           
        Cs_cat  = Cs

        As  = As_base.repeat(k, 1)     
        Ds  = Ds_base.repeat(k)        
        dtb = dt_bias.repeat(k)        

        out_y = self.selective_scan(
            xs_cat, dts_cat, As, Bs_cat, Cs_cat, Ds, z=None,
            delta_bias=dtb, delta_softplus=True, return_last_state=False,
        ).view(B, k, -1, L)  

        restored = []
        for j, idx in enumerate(top_idx.tolist()):
            restored.append(out_y[:, j].index_select(dim=-1, index=invs[idx]))
        Y = torch.stack(restored, dim=1)               

        y = (Y * w_sel).sum(dim=1)                      
        y = y.transpose(1, 2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out

class SpatialSpectralBlock(nn.Module):
    """Dual-path block: CGSSM + FSF + FFN."""
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias',
                 use_spatial_mixer=True, use_spectral_filter=True):
        super().__init__()
        self.use_spatial_mixer = use_spatial_mixer
        self.use_spectral_filter = use_spectral_filter

        if use_spatial_mixer:
            self.norm_spatial = LayerNorm(dim, LayerNorm_type)
            self.spatial_mixer = CGSSM(d_model=dim, bias=bias, max_dirs=3, select_policy="content")
            self.alpha = nn.Parameter(torch.ones(1))
            self.alpha_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(dim, dim // 4, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(dim // 4, 1, 1),
                nn.Sigmoid(),
            )
        if use_spectral_filter:
            self.norm_spectral = LayerNorm(dim, LayerNorm_type)
            self.spectral_filter = FSF(dim)
            self.beta = nn.Parameter(torch.ones(1))
            self.beta_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(dim, dim // 4, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(dim // 4, 1, 1),
                nn.Sigmoid(),
            )

        self.norm_ffn = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):  # (B,C,H,W)
        if self.use_spatial_mixer:
            n1 = self.norm_spatial(x)
            B, C, H, W = n1.shape
            n1 = n1.permute(0, 2, 3, 1).contiguous()
            y = self.spatial_mixer(n1).permute(0, 3, 1, 2).contiguous()
            gate = self.alpha_gate(self.norm_spatial(x))
            x = x + self.alpha * gate * y

        if self.use_spectral_filter:
            n2 = self.norm_spectral(x)
            spec_res = self.spectral_filter(n2, return_residual=True)
            gate = self.beta_gate(n2)
            x = x + self.beta * gate * spec_res

        x = x + self.ffn(self.norm_ffn(x))
        return x

class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

class PatchEmbedConv(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)

class PixelUnshuffleDown(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelUnshuffle(2),  
        )

    def forward(self, x):
        return self.body(x)

class PixelShuffleUp(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)

class CrossBandGuidedFusion(nn.Module):
    def __init__(self, C, k=3, gamma_max=0.35,
                 s2f_separable=True,  
                 gate_ds=2,           
                 detach_gate=False,   
                 reduction=4):        
        super().__init__()
        self.C = C
        self.k = k
        self.gamma_max = gamma_max
        self.gate_ds = gate_ds
        self.detach_gate = detach_gate
        hid = max(C // reduction, 1)

        self.norm_spatial  = nn.GroupNorm(1, C)
        self.norm_spectral = nn.GroupNorm(1, C)
        self.avg_pool3 = nn.AvgPool2d(3, 1, 1)

        self.f2s_dw = nn.Conv2d(C, C, k, padding=k // 2, groups=C, bias=False)

        if s2f_separable:
            self.s2f_dw = nn.Conv2d(C, C, k, padding=k // 2, groups=C, bias=False)
            self.s2f_pw = nn.Conv2d(C, C, 1, bias=False)
            self.s2f_is_sep = True
        else:
            self.s2f = nn.Conv2d(C, C, k, padding=k // 2, bias=False)
            self.s2f_is_sep = False

        self.local_gate = nn.Sequential(
            nn.Conv2d(2 * C, hid, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hid, 2, 1, bias=True) 
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * C, hid, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hid, 2, 1), nn.Sigmoid()
        )

        self.fixed_refine = nn.Conv2d(C, C, 3, padding=1, groups=C, bias=False)
        with torch.no_grad():
            w = torch.zeros(C, 1, 3, 3)
            w[:] = 1.0 / 9.0
            self.fixed_refine.weight.copy_(w)
        for p in self.fixed_refine.parameters():
            p.requires_grad = False

        for m in self.local_gate.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1.0)
 
        self.local_gate[-1].bias.data[:] = -2.0

        self.scale_spec2spa_raw = nn.Parameter(torch.tensor(0.0))  
        self.scale_spa2spec_raw = nn.Parameter(torch.tensor(0.0))  

    @staticmethod
    def _cos(a, b): 
        return F.cosine_similarity(a, b, dim=1, eps=1e-6).unsqueeze(1).clamp(0, 1)

    def _split_low_high(self, x):
        low = self.avg_pool3(x)
        return low, x - low

    def forward(self, spatial_feat, spectral_feat):
        B, C, H, W = spatial_feat.shape
        spa_n  = self.norm_spatial(spatial_feat)
        spec_n = self.norm_spectral(spectral_feat)

        spec_low, _ = self._split_low_high(spec_n)
        _, spa_high = self._split_low_high(spa_n)

        if self.gate_ds > 1:
            ds = self.gate_ds
            spa_g  = F.avg_pool2d(spa_n,  kernel_size=ds, stride=ds)
            spec_g = F.avg_pool2d(spec_n, kernel_size=ds, stride=ds)
        else:
            spa_g, spec_g = spa_n, spec_n

        gate_in   = torch.cat([spa_g, spec_g], dim=1)
        g_local_d = self.local_gate(gate_in)        
        g_se      = self.se(gate_in)               
        sim_d     = self._cos(spa_g, spec_g)        

        if self.gate_ds > 1:
            g_local = F.interpolate(g_local_d, size=(H, W), mode='bilinear', align_corners=False)
            sim_pos = F.interpolate(sim_d, size=(H, W), mode='bilinear', align_corners=False)
        else:
            g_local, sim_pos = g_local_d, sim_d

        if self.detach_gate:
            g_local = g_local.detach()
            g_se    = g_se.detach()
            sim_pos = sim_pos.detach()

        w_spec2spa = torch.sigmoid(g_local[:, 0:1])
        w_spa2spec = torch.sigmoid(g_local[:, 1:2])
        c_spec2spa = g_se[:, 0:1]
        c_spa2spec = g_se[:, 1:2]

        delta_spatial = self.f2s_dw(spec_low)
        
        if self.s2f_is_sep:
            delta_spectral = self.s2f_dw(spa_high)
            delta_spectral = self.s2f_pw(delta_spectral)
        else:
            delta_spectral = self.s2f(spa_high)

        delta_spatial  = self.fixed_refine(delta_spatial)
        delta_spectral = self.fixed_refine(delta_spectral)

        s_spec2spa = torch.sigmoid(self.scale_spec2spa_raw) * self.gamma_max
        s_spa2spec = torch.sigmoid(self.scale_spa2spec_raw) * self.gamma_max

        spatial_out  = spatial_feat  + s_spec2spa * sim_pos * c_spec2spa * w_spec2spa * delta_spatial
        spectral_out = spectral_feat + s_spa2spec * sim_pos * c_spa2spec * w_spa2spec * delta_spectral
        return spatial_out, spectral_out

class SSMFDNet(nn.Module):
    """SSMFDNet: spatial × spectral dual-branch U-Net variant."""
    def __init__(self,
                 inp_channels=3,
                 out_channels=3,
                 dim=48,
                 num_blocks=(2, 4, 4),
                 spectral_num_blocks=(2, 4, 4, 6),
                 num_refinement_blocks=4,
                 heads=(1, 2, 4, 8), 
                 ffn_expansion_factor=2.66,
                 bias=False,
                 LayerNorm_type='WithBias',
                 dual_pixel_task=False):
        super().__init__()

        self.cross_fusion_units = nn.ModuleList([
            CrossBandGuidedFusion(C=int(dim * 2),      s2f_separable=True,  gate_ds=2, detach_gate=False),
            CrossBandGuidedFusion(C=int(dim * 2 ** 2), s2f_separable=False, gate_ds=2, detach_gate=False),
            CrossBandGuidedFusion(C=int(dim * 2),      s2f_separable=True,  gate_ds=2, detach_gate=False),
            CrossBandGuidedFusion(C=int(dim),          s2f_separable=True,  gate_ds=2, detach_gate=False),
        ])

        self.patch_embed = PatchEmbedConv(inp_channels, dim, bias)

        # spatial
        self.spatial_enc1 = nn.Sequential(*[
            SpatialSpectralBlock(dim=dim, ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=True, use_spectral_filter=False) for _ in range(num_blocks[0])
        ])
        self.spatial_down1_2 = PixelUnshuffleDown(dim)
        self.spatial_enc2 = nn.Sequential(*[
            SpatialSpectralBlock(dim=int(dim * 2 ** 1), ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=True, use_spectral_filter=False) for _ in range(num_blocks[1])
        ])
        self.spatial_down2_3 = PixelUnshuffleDown(int(dim * 2 ** 1))
        self.spatial_enc3 = nn.Sequential(*[
            SpatialSpectralBlock(dim=int(dim * 2 ** 2), ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=True, use_spectral_filter=False) for _ in range(num_blocks[2])
        ])
        self.spatial_down3_4 = PixelUnshuffleDown(int(dim * 2 ** 2))

        # frequency
        self.spectral_enc1 = nn.Sequential(*[
            SpatialSpectralBlock(dim=dim, ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=False, use_spectral_filter=True) for _ in range(spectral_num_blocks[0])
        ])
        self.spectral_down1_2 = PixelUnshuffleDown(dim)
        self.spectral_enc2 = nn.Sequential(*[
            SpatialSpectralBlock(dim=int(dim * 2 ** 1), ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=False, use_spectral_filter=True) for _ in range(spectral_num_blocks[1])
        ])
        self.spectral_down2_3 = PixelUnshuffleDown(int(dim * 2 ** 1))
        self.spectral_enc3 = nn.Sequential(*[
            SpatialSpectralBlock(dim=int(dim * 2 ** 2), ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=False, use_spectral_filter=True) for _ in range(spectral_num_blocks[2])
        ])
        self.spectral_down3_4 = PixelUnshuffleDown(int(dim * 2 ** 2))

        # Latent
        self.shared_latent = nn.Sequential(*[
            SpatialSpectralBlock(dim=int(dim * 2 ** 3), ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=True, use_spectral_filter=True) for _ in range(spectral_num_blocks[3])
        ])

        self.spatial_up4_3 = PixelShuffleUp(int(dim * 2 ** 3))
        self.fuse_dec3 = ECAFuse(channels=int(dim * 8), k_size=5)
        self.spatial_reduce3 = nn.Conv2d(int(dim * 2 ** 3), int(dim * 2 ** 2), kernel_size=1, bias=bias)
        self.spatial_dec3 = nn.Sequential(*[
            SpatialSpectralBlock(dim=int(dim * 2 ** 2), ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=True, use_spectral_filter=False) for _ in range(num_blocks[2])
        ])

        self.spectral_up4_3 = PixelShuffleUp(int(dim * 2 ** 3))
        self.fuse_spec_dec3 = ECAFuse(channels=int(dim * 8), k_size=5)
        self.spectral_reduce3 = nn.Conv2d(int(dim * 2 ** 3), int(dim * 2 ** 2), kernel_size=1, bias=bias)
        self.spectral_dec3 = nn.Sequential(*[
            SpatialSpectralBlock(dim=int(dim * 2 ** 2), ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=False, use_spectral_filter=True) for _ in range(spectral_num_blocks[2])
        ])

        self.spatial_up3_2 = PixelShuffleUp(int(dim * 2 ** 2))
        self.fuse_dec2 = ECAFuse(channels=int(dim * 4), k_size=5)
        self.spatial_reduce2 = nn.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias)
        self.spatial_dec2 = nn.Sequential(*[
            SpatialSpectralBlock(dim=int(dim * 2 ** 1), ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=True, use_spectral_filter=False) for _ in range(num_blocks[1])
        ])

        self.spectral_up3_2 = PixelShuffleUp(int(dim * 2 ** 2))
        self.fuse_spec_dec2 = ECAFuse(channels=int(dim * 4), k_size=5)
        self.spectral_reduce2 = nn.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias)
        self.spectral_dec2 = nn.Sequential(*[
            SpatialSpectralBlock(dim=int(dim * 2 ** 1), ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=False, use_spectral_filter=True) for _ in range(spectral_num_blocks[1])
        ])

        self.spatial_up2_1 = PixelShuffleUp(int(dim * 2 ** 1))
        self.fuse_dec1 = ECAFuse(channels=int(dim * 2), k_size=5)
        self.spatial_reduce1 = nn.Conv2d(int(dim * 2), int(dim), kernel_size=1, bias=bias)
        self.spatial_dec1 = nn.Sequential(*[
            SpatialSpectralBlock(dim=int(dim), ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=True, use_spectral_filter=False) for _ in range(num_blocks[0])
        ])

        self.spectral_up2_1 = PixelShuffleUp(int(dim * 2 ** 1))
        self.fuse_spec_dec1 = ECAFuse(channels=int(dim * 2), k_size=5)
        self.spectral_reduce1 = nn.Conv2d(int(dim * 2), int(dim), kernel_size=1, bias=bias)
        self.spectral_dec1 = nn.Sequential(*[
            SpatialSpectralBlock(dim=int(dim), ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=False, use_spectral_filter=True) for _ in range(spectral_num_blocks[0])
        ])

        # refine
        self.refine = nn.Sequential(*[
            SpatialSpectralBlock(dim=int(dim * 2 ** 1), ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type,
                                 use_spatial_mixer=True, use_spectral_filter=True) for _ in range(num_refinement_blocks)
        ])

        self.dual_pixel_task = dual_pixel_task
        if self.dual_pixel_task:
            self.skip_conv = nn.Conv2d(dim, int(dim * 2 ** 1), kernel_size=1, bias=bias)

        self.out_head = nn.Conv2d(int(dim * 2 ** 1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, inp_img):
        x0 = self.patch_embed(inp_img)

        spatial_1  = self.spatial_enc1(x0)
        spectral_1 = self.spectral_enc1(x0)

        # level2
        spatial_2_in  = self.spatial_down1_2(spatial_1)
        spectral_2_in = self.spectral_down1_2(spectral_1)
        spatial_2_in, spectral_2_in = self.cross_fusion_units[0](spatial_2_in, spectral_2_in)
        spatial_2  = self.spatial_enc2(spatial_2_in)
        spectral_2 = self.spectral_enc2(spectral_2_in)

        # level3
        spatial_3_in  = self.spatial_down2_3(spatial_2)
        spectral_3_in = self.spectral_down2_3(spectral_2)
        spatial_3_in, spectral_3_in = self.cross_fusion_units[1](spatial_3_in, spectral_3_in)
        spatial_3  = self.spatial_enc3(spatial_3_in)
        spectral_3 = self.spectral_enc3(spectral_3_in)

        # latent
        spatial_4_in  = self.spatial_down3_4(spatial_3)
        spectral_4_in = self.spectral_down3_4(spectral_3)
        spatial_lat = self.shared_latent(spatial_4_in)
        spectral_lat = self.shared_latent(spectral_4_in)

        # level3
        spatial_dec3_in = self.spatial_up4_3(spatial_lat)
        spatial_dec3_in = torch.cat([spatial_dec3_in, spatial_3], dim=1)
        spatial_dec3_in = self.fuse_dec3(spatial_dec3_in)        # << ECAFuse
        spatial_dec3_in = self.spatial_reduce3(spatial_dec3_in)

        spectral_dec3_in = self.spectral_up4_3(spectral_lat)
        spectral_dec3_in = torch.cat([spectral_dec3_in, spectral_3], dim=1)
        spectral_dec3_in = self.fuse_spec_dec3(spectral_dec3_in)  # << ECAFuse
        spectral_dec3_in = self.spectral_reduce3(spectral_dec3_in)

        spatial_dec3  = self.spatial_dec3(spatial_dec3_in)
        spectral_dec3 = self.spectral_dec3(spectral_dec3_in)

        # level2
        spatial_dec2_in = self.spatial_up3_2(spatial_dec3)
        spatial_dec2_in = torch.cat([spatial_dec2_in, spatial_2], dim=1)
        spatial_dec2_in = self.fuse_dec2(spatial_dec2_in)       
        spatial_dec2_in = self.spatial_reduce2(spatial_dec2_in)

        spectral_dec2_in = self.spectral_up3_2(spectral_dec3)
        spectral_dec2_in = torch.cat([spectral_dec2_in, spectral_2], dim=1)
        spectral_dec2_in = self.fuse_spec_dec2(spectral_dec2_in) 
        spectral_dec2_in = self.spectral_reduce2(spectral_dec2_in)

        spatial_dec2_in, spectral_dec2_in = self.cross_fusion_units[2](spatial_dec2_in, spectral_dec2_in)

        spatial_dec2  = self.spatial_dec2(spatial_dec2_in)
        spectral_dec2 = self.spectral_dec2(spectral_dec2_in)

        # level1
        spatial_dec1_in = self.spatial_up2_1(spatial_dec2)
        spatial_dec1_in = torch.cat([spatial_dec1_in, spatial_1], dim=1)
        spatial_dec1_in = self.fuse_dec1(spatial_dec1_in)       
        spatial_dec1_in = self.spatial_reduce1(spatial_dec1_in)

        spectral_dec1_in = self.spectral_up2_1(spectral_dec2)
        spectral_dec1_in = torch.cat([spectral_dec1_in, spectral_1], dim=1)
        spectral_dec1_in = self.fuse_spec_dec1(spectral_dec1_in)  
        spectral_dec1_in = self.spectral_reduce1(spectral_dec1_in)

        spatial_dec1_in, spectral_dec1_in = self.cross_fusion_units[3](spatial_dec1_in, spectral_dec1_in)

        spatial_dec1  = self.spatial_dec1(spatial_dec1_in)
        spectral_dec1 = self.spectral_dec1(spectral_dec1_in)

        # refine
        fused = torch.cat([spatial_dec1, spectral_dec1], dim=1)
        out = self.refine(fused)

        if self.dual_pixel_task:
            out = out + self.skip_conv(x0)
            out = self.out_head(out)
        else:
            out = self.out_head(out) + inp_img
        return out
