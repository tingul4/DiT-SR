# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

import math
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from .basic_ops import (
    linear,
    conv_nd,
    avg_pool_nd,
    normalization,
    timestep_embedding,
)
from .swin_transformer_v2 import BasicLayer, TimestepBlock

try:
    import xformers
    import xformers.ops as xop
    XFORMERS_IS_AVAILBLE = True
except:
    XFORMERS_IS_AVAILBLE = False


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """
    A sequential module that passes timestep embeddings to the children that
    support it as an extra input.
    """

    def forward(self, x, emb):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    """
    An upsampling layer with an optional convolution.
    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 upsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = conv_nd(dims, self.channels, self.out_channels, 3, padding=1)

    def forward(self, x):
        assert x.shape[1] == self.channels
        if self.dims == 3:
            x = F.interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest"
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    """
    A downsampling layer with an optional convolution.
    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 downsampling occurs in the inner-two dimensions.
    """
    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = conv_nd(
                dims, self.channels, self.out_channels, 3, stride=stride, padding=1
            )
        else:
            assert self.channels == self.out_channels
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)


# ============================================================================
# NEW: Difference Context Integration for SR with Timestep-Adaptive Downsampling
# ============================================================================

class DifferenceContextExtractor(nn.Module):
    """
    Extract difference context for SR task with timestep-adaptive downsampling.
    
    Process:
    1. I (original HR) → Downsample α(t)× → D (simulated LR)
    2. D → Upsample α(t)× → S (bicubic upsampled)
    3. Difference = I - S (residual/details to recover)
    4. Compute statistics of this difference as context
    
    where α(t) = min_downsample + (max_downsample - min_downsample) * (t / T)
    - At t=0 (clean): α=min (e.g., 2x) → captures high-frequency details
    - At t=T (noisy): α=max (e.g., 16x) → captures low-frequency textures
    """
    
    def __init__(
        self,
        in_channels=3,
        downsample_factor=2,        # min downsample at t=0
        max_downsample_factor=16,   # max downsample at t=T
        num_timesteps=15,           # total timesteps
        context_dim=512,
        use_spatial_stats=True
    ):
        super().__init__()
        self.in_channels = in_channels
        self.min_downsample = downsample_factor
        self.max_downsample = max_downsample_factor
        self.num_timesteps = num_timesteps
        self.context_dim = context_dim
        self.use_spatial_stats = use_spatial_stats
        
        # MLP to process difference statistics
        if use_spatial_stats:
            # Mean, std, min, max per channel = 4 * channels
            stat_dim = 4 * in_channels
        else:
            # Just mean and std = 2 * channels
            stat_dim = 2 * in_channels
        
        self.diff_mlp = nn.Sequential(
            linear(stat_dim, context_dim),
            nn.SiLU(),
            linear(context_dim, context_dim),
            nn.SiLU(),
            linear(context_dim, context_dim)
        )
        
        print(f'✅ Difference Context Extractor initialized!')
        print(f'   Downsample range: {self.min_downsample}x ~ {self.max_downsample}x')
        print(f'   Num timesteps: {num_timesteps}')
        print(f'   Context dim: {context_dim}')
        print(f'   Use spatial stats: {use_spatial_stats}')
    
    def get_adaptive_downsample_factor(self, timestep):
        """
        Compute downsampling factor based on timestep using log-scale interpolation.
        
        Args:
            timestep: scalar or [B] tensor, values in [0, num_timesteps]
            
        Returns:
            downsample_factor: float, log-scale interpolated between min and max
        """
        if isinstance(timestep, th.Tensor):
            # Use mean timestep for batch
            t_val = timestep.float().mean().item()
        else:
            t_val = float(timestep)
        
        # Normalize to [0, 1]: t=0 → 0, t=15 → 1
        t_norm = t_val / self.num_timesteps
        
        # Log-scale interpolation: t=0 → min, t=15 → max
        # log2(2) = 1, log2(128) = 7
        import math
        log_min = math.log2(self.min_downsample)  # log2(2) = 1
        log_max = math.log2(self.max_downsample)  # log2(128) = 7
        
        log_factor = log_min + (log_max - log_min) * t_norm
        factor = 2 ** log_factor
        
        return factor
    
    def compute_difference_map(self, hr_image, downsample_factor):
        """
        Compute I - S where S is bicubic upsampled from downsampled I.
        
        Args:
            hr_image: [B, C, H, W] high-resolution image
            downsample_factor: float, adaptive downsampling ratio
            
        Returns:
            diff_map: [B, C, H, W] difference map
        """
        # Step 1: Downsample (simulate LR)
        D = F.interpolate(
            hr_image,
            scale_factor=1.0/downsample_factor,
            mode='area'
        )
        
        # Step 2: Upsample back (bicubic for better quality)
        S = F.interpolate(
            D,
            size=(hr_image.shape[2], hr_image.shape[3]),
            mode='bicubic',
            align_corners=False
        )
        
        # Step 3: Compute difference
        diff_map = hr_image - S
        
        return diff_map
    
    def extract_statistics(self, diff_map):
        """
        Extract statistics from difference map.
        
        Args:
            diff_map: [B, C, H, W] difference map
            
        Returns:
            stats: [B, stat_dim] statistics vector
        """
        B, C, H, W = diff_map.shape
        
        # Flatten spatial dimensions for statistics
        diff_flat = diff_map.view(B, C, -1)  # [B, C, H*W]
        
        # Compute basic statistics
        mean = diff_flat.mean(dim=2)  # [B, C]
        std = diff_flat.std(dim=2)    # [B, C]
        
        if self.use_spatial_stats:
            # Additional spatial statistics
            min_val = diff_flat.min(dim=2)[0]  # [B, C]
            max_val = diff_flat.max(dim=2)[0]  # [B, C]
            
            # Concatenate all statistics
            stats = th.cat([mean, std, min_val, max_val], dim=1)  # [B, 4*C]
        else:
            stats = th.cat([mean, std], dim=1)  # [B, 2*C]
        
        return stats
    
    def forward(self, hr_image, timestep=None):
        """
        Extract difference context from HR image with timestep-adaptive downsampling.
        
        Args:
            hr_image: [B, C, H, W] high-resolution image
            timestep: [B] or scalar, current timestep (optional)
            
        Returns:
            diff_context: [B, context_dim] difference context embedding
            diff_map: [B, C, H, W] difference map (for visualization/debugging)
        """
        # Get adaptive downsampling factor
        if timestep is not None:
            downsample_factor = self.get_adaptive_downsample_factor(timestep)
        else:
            # Fallback to default min (for backward compatibility)
            downsample_factor = self.min_downsample
        
        # Compute difference map with adaptive factor
        diff_map = self.compute_difference_map(hr_image, downsample_factor)
        
        # Extract statistics
        stats = self.extract_statistics(diff_map)
        
        # Process through MLP to get context embedding
        diff_context = self.diff_mlp(stats)
        
        return diff_context, diff_map


class DifferenceConditionedTimeEmbed(nn.Module):
    """
    Enhanced time embedding that incorporates timestep-adaptive difference context.
    
    This module combines:
    1. Standard timestep embedding
    2. Timestep-adaptive difference context from HR image
       - Early timesteps (large t): uses larger downsampling for low-freq
       - Late timesteps (small t): uses smaller downsampling for high-freq
    
    Usage: Replaces the standard time_embed in DiTSRModel
    """
    
    def __init__(
        self,
        model_channels,
        time_embed_dim,
        diff_context_dim=512,
        hr_channels=3,
        downsample_factor=2,        # min downsample
        max_downsample_factor=16,   # max downsample
        num_timesteps=15,           # total timesteps
        use_spatial_stats=True,
        use_diff_context=True
    ):
        super().__init__()
        self.model_channels = model_channels
        self.time_embed_dim = time_embed_dim
        self.diff_context_dim = diff_context_dim
        self.use_diff_context = use_diff_context
        
        # Standard time embedding
        self.time_mlp = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )
        
        if use_diff_context:
            # Difference context extractor with timestep-adaptive downsampling
            self.diff_extractor = DifferenceContextExtractor(
                in_channels=hr_channels,
                downsample_factor=downsample_factor,
                max_downsample_factor=max_downsample_factor,
                num_timesteps=num_timesteps,
                context_dim=diff_context_dim,
                use_spatial_stats=use_spatial_stats
            )
            
            # Fusion MLP to combine time and difference embeddings
            self.fusion_mlp = nn.Sequential(
                linear(time_embed_dim + diff_context_dim, time_embed_dim),
                nn.SiLU(),
                linear(time_embed_dim, time_embed_dim)
            )
            
            print(f'✅ Difference-Conditioned Time Embedding initialized!')
            print(f'   Time embed dim: {time_embed_dim}')
            print(f'   Diff context dim: {diff_context_dim}')
            print(f'   Timestep-adaptive: {downsample_factor}x ~ {max_downsample_factor}x')
        else:
            print(f'⚠️  Difference Context disabled (ablation mode)')
    
    def forward(self, timestep_emb, hr_image=None, timestep_raw=None):
        """
        Process time embedding with optional timestep-adaptive difference context.
        
        Args:
            timestep_emb: [B, model_channels] processed timestep embedding
            hr_image: [B, C, H, W] HR image (optional, for training)
            timestep_raw: [B] or scalar, raw timestep values (NEW, for adaptation)
            
        Returns:
            emb: [B, time_embed_dim] enhanced embedding
            diff_map: [B, C, H, W] difference map (or None)
        """
        # Standard time embedding
        time_emb = self.time_mlp(timestep_emb)
        
        # If difference context is enabled and HR image provided
        if self.use_diff_context and hr_image is not None:
            # Extract difference context with timestep-adaptive downsampling
            diff_context, diff_map = self.diff_extractor(
                hr_image,
                timestep=timestep_raw  # Pass raw timestep for adaptation
            )
            
            # Combine with time embedding
            combined = th.cat([time_emb, diff_context], dim=1)
            emb = self.fusion_mlp(combined)
        else:
            # No difference context (inference or ablation)
            emb = time_emb
            diff_map = None
        
        return emb, diff_map


# ============================================================================
# Modified DiTSRModel with Timestep-Adaptive Difference Context Integration
# ============================================================================

class DiTSRModel(nn.Module): 
    """
    The full UNet model with attention and timestep embedding.
    
    NEW: Added Timestep-Adaptive Difference Context Integration
    - Computes I - Bicubic_Upsample(Downsample(I, α(t))) as difference map
    - Downsampling ratio α(t) adapts based on timestep:
      * t=0 (clean): Small α (e.g., 2x) → captures high-frequency details
      * t=T (noisy): Large α (e.g., 16x) → captures low-frequency textures
    - Uses difference statistics to guide the diffusion process
    - Can be disabled for ablation studies
    
    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param attention_resolutions: a collection of downsample rates at which
        attention will take place. May be a set, list, or tuple.
    :param dropout: the dropout probability.
    :param channel_mult: channel multiplier for each level of the UNet.
    :param conv_resample: if True, use learned convolutions for upsampling and
        downsampling.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param num_classes: if specified (as an int), then this model will be
        class-conditional with `num_classes` classes.
    :param num_heads: the number of attention heads in each attention layer.
    :param num_heads_channels: if specified, ignore num_heads and instead use
                               a fixed channel width per attention head.
    :param use_new_attention_order: use a different attention pattern for potentially
                                    increased efficiency.
    :param patch_norm: patch normalization in swin transformer
    :param swin_embed_norm: embed_dim in swin transformer
    :param use_diff_context: NEW - whether to use difference context integration
    :param diff_context_dim: NEW - dimension of difference context embedding
    :param diff_downsample_factor: NEW - min downsampling factor (at t=0)
    :param max_diff_downsample_factor: NEW - max downsampling factor (at t=T)
    :param num_timesteps: NEW - total number of timesteps
    """

    def __init__(
        self,
        image_size,
        in_channels,
        model_channels,
        out_channels,
        attention_resolutions,
        dropout=0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        use_fp16=False,
        num_heads=1,
        num_head_channels=-1,
        swin_depth=2,
        swin_embed_dim=96,
        window_size=8,
        mlp_ratio=2.0,
        patch_norm=False,
        cond_lq=True,
        cond_mask=False,
        lq_size=256,
        lq_channels=None,
        swin_attn_type='AdaLN',
        # NEW parameters for timestep-adaptive difference context
        use_diff_context=True,              # Set to True to enable
        diff_context_dim=512,
        diff_downsample_factor=2,           # min at t=0 (high-freq)
        max_diff_downsample_factor=64,      # max at t=T (low-freq)
        num_timesteps=15,                   # total timesteps
        use_spatial_stats=True,
        **kwargs,
    ):
        super().__init__()

        if num_heads == -1:
            assert swin_embed_dim % num_head_channels == 0 and num_head_channels > 0

        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.cond_lq = cond_lq
        self.cond_mask = cond_mask
        self.use_diff_context = use_diff_context

        time_embed_dim = model_channels * 4  # 640 = 160 * 4
        
        # NEW: Enhanced time embedding with timestep-adaptive difference context
        if use_diff_context:
            self.time_embed = DifferenceConditionedTimeEmbed(
                model_channels=model_channels,
                time_embed_dim=time_embed_dim,
                diff_context_dim=diff_context_dim,
                hr_channels=3,  # RGB
                downsample_factor=diff_downsample_factor,
                max_downsample_factor=max_diff_downsample_factor,
                num_timesteps=num_timesteps,
                use_spatial_stats=use_spatial_stats,
                use_diff_context=True
            )
        else:
            # Original time embedding (for ablation)
            self.time_embed = DifferenceConditionedTimeEmbed(
                model_channels=model_channels,
                time_embed_dim=time_embed_dim,
                diff_context_dim=diff_context_dim,
                hr_channels=3,
                downsample_factor=diff_downsample_factor,
                max_downsample_factor=max_diff_downsample_factor,
                num_timesteps=num_timesteps,
                use_spatial_stats=use_spatial_stats,
                use_diff_context=False  # Disabled
            )

        if cond_lq and lq_size == image_size: 
            self.feature_extractor = nn.Identity()
            base_chn = 4 if cond_mask else 3    # lq_channel
            base_chn = lq_channels if lq_channels else base_chn
        else:
            feature_extractor = []
            feature_chn = 4 if cond_mask else 3
            base_chn = 16
                
            for ii in range(int(math.log(lq_size / image_size) / math.log(2))):
                feature_extractor.append(nn.Conv2d(feature_chn, base_chn, 3, 1, 1))
                feature_extractor.append(nn.SiLU())
                feature_extractor.append(Downsample(base_chn, True, out_channels=base_chn*2))
                base_chn *= 2
                feature_chn = base_chn
            self.feature_extractor = nn.Sequential(*feature_extractor)

        ch = input_ch = int(channel_mult[0] * model_channels)   # 160 * 1
        in_channels += base_chn     # 6 = 3+3
        self.unet_in_channels = in_channels #   save for calculate flops     
        self.input_blocks = nn.ModuleList(
            [TimestepEmbedSequential(conv_nd(dims, in_channels, ch, 3, padding=1))]
        )
        input_block_chans = [ch]
        ds = image_size     # 64
        for level, mult in enumerate(channel_mult):
            layers = []
            if ds in attention_resolutions:
                layers.append(
                    BasicLayer(
                            in_chans=ch,
                            embed_dim=swin_embed_dim,
                            num_heads=num_heads if num_head_channels == -1 else swin_embed_dim // num_head_channels,
                            window_size=window_size,
                            depth=swin_depth,
                            img_size=ds,
                            patch_size=1,
                            mlp_ratio=mlp_ratio,
                            qkv_bias=True,
                            qk_scale=None,
                            drop=dropout,
                            attn_drop=0.,
                            drop_path=0.,
                            use_checkpoint=False,
                            norm_layer=normalization,
                            patch_norm=patch_norm,
                            swin_attn_type=swin_attn_type,
                            time_embed_dim=time_embed_dim,
                            **kwargs,
                        )
                )
            self.input_blocks.append(TimestepEmbedSequential(*layers))
            input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = int(channel_mult[level + 1] * model_channels)
                self.input_blocks.append(TimestepEmbedSequential(Downsample(ch, conv_resample, dims=dims, out_channels=out_ch)))
                ch = out_ch
                input_block_chans.append(ch)
                ds //= 2

        self.middle_block = TimestepEmbedSequential(
            BasicLayer(
                    in_chans=ch,
                    embed_dim=swin_embed_dim,
                    num_heads=num_heads if num_head_channels == -1 else swin_embed_dim // num_head_channels,
                    window_size=window_size,
                    depth=swin_depth,
                    img_size=ds,
                    patch_size=1,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    qk_scale=None,
                    drop=dropout,
                    attn_drop=0.,
                    drop_path=0.,
                    use_checkpoint=False,
                    norm_layer=normalization,
                    patch_norm=patch_norm,
                    swin_attn_type=swin_attn_type,
                    time_embed_dim=time_embed_dim,
                    **kwargs,
                     ),
        )

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            ich = input_block_chans.pop()
            layers = [
                conv_nd(2, ch + ich, int(model_channels * mult), 3, stride=1, padding=1)
            ]
            ch = int(model_channels * mult)
            if ds in attention_resolutions:
                layers.append(
                    BasicLayer(
                            in_chans=ch,
                            embed_dim=swin_embed_dim,
                            num_heads=num_heads if num_head_channels == -1 else swin_embed_dim // num_head_channels,
                            window_size=window_size,
                            depth=swin_depth,
                            img_size=ds,
                            patch_size=1,
                            mlp_ratio=mlp_ratio,
                            qkv_bias=True,
                            qk_scale=None,
                            drop=dropout,
                            attn_drop=0.,
                            drop_path=0.,
                            use_checkpoint=False,
                            norm_layer=normalization,
                            patch_norm=patch_norm,
                            swin_attn_type=swin_attn_type,
                            time_embed_dim=time_embed_dim,
                            **kwargs,
                                )
                )
            self.output_blocks.append(TimestepEmbedSequential(*layers))
            
            ich = input_block_chans.pop()
            layers = [
                conv_nd(2, ch + ich, int(model_channels * mult), 3, stride=1, padding=1)
            ]
            ch = int(model_channels * mult)
            if ds in attention_resolutions:
                layers.append(
                    BasicLayer(
                            in_chans=ch,
                            embed_dim=swin_embed_dim,
                            num_heads=num_heads if num_head_channels == -1 else swin_embed_dim // num_head_channels,
                            window_size=window_size,
                            depth=1,
                            img_size=ds,
                            patch_size=1,
                            mlp_ratio=mlp_ratio,
                            qkv_bias=True,
                            qk_scale=None,
                            drop=dropout,
                            attn_drop=0.,
                            drop_path=0.,
                            use_checkpoint=False,
                            norm_layer=normalization,
                            patch_norm=patch_norm,
                            swin_attn_type=swin_attn_type,
                            time_embed_dim=time_embed_dim,
                            **kwargs,
                                )
                )

            if level > 0 :
                out_ch = int(channel_mult[level - 1] * model_channels)

                layers.append(Upsample(ch, conv_resample, dims=dims, out_channels=out_ch))
                ds *= 2
                ch = out_ch
            self.output_blocks.append(TimestepEmbedSequential(*layers))

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            conv_nd(dims, input_ch, out_channels, 3, padding=1),
        )

    def forward(self, x, timesteps, lq=None, mask=None, hr=None):
        """
        Apply the model to an input batch with timestep-adaptive difference context.
        
        Args:
            x: [B, C, H, W] noisy input (z_t)
            timesteps: [B] raw timestep values in [0, num_timesteps]
            lq: [B, C, H_lq, W_lq] low-quality condition image
            mask: [B, 1, H, W] optional mask
            hr: [B, C, H, W] optional clean HR ground truth
        
        Returns:
            out: [B, C, H, W] predicted noise or image
        """
        hs = []
        
        # Compute timestep embedding
        t_emb = timestep_embedding(timesteps, self.model_channels)
        
        # Strategy for HR image selection for difference context
        if self.use_diff_context:
            if hr is not None:
                # Explicit HR provided (e.g., during training with clean GT)
                hr_for_context = hr
            else:
                # Use current x (which is z_t during training/inference)
                # At early timesteps (large t), x is very noisy → large downsample
                # At late timesteps (small t), x is close to clean HR → small downsample
                # The timestep-adaptive mechanism handles this automatically
                hr_for_context = x
        else:
            hr_for_context = None
        
        # Compute enhanced embedding with timestep-adaptive difference context
        emb, diff_map = self.time_embed(
            t_emb,           # Processed timestep embedding
            hr_for_context,  # HR image for difference computation
            timesteps        # Raw timestep for adaptive downsampling
        )
        emb = emb.type(self.dtype)
        
        # Store for debugging/visualization
        self._last_diff_map = diff_map

        # Process LQ condition
        if lq is not None:
            assert self.cond_lq
            if mask is not None:
                assert self.cond_mask
                lq = th.cat([lq, mask], dim=1)
            lq = self.feature_extractor(lq.type(self.dtype))
            x = th.cat([x, lq], dim=1)

        # U-Net forward pass
        h = x.type(self.dtype)
        for ii, module in enumerate(self.input_blocks):
            h = module(h, emb)
            hs.append(h)
        h = self.middle_block(h, emb)
        for module in self.output_blocks:
            h = th.cat([h, hs.pop()], dim=1)
            h = module(h, emb)
        h = h.type(x.dtype)
        out = self.out(h)
        
        return out