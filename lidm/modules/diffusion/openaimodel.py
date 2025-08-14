from abc import abstractmethod
import math

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from ..basic import (
    checkpoint,
    conv_nd,
    linear,
    avg_pool_nd,
    zero_module,
    normalization,
    timestep_embedding,
)
from ...modules.attention import SpatialTransformer


# dummy replace
def convert_module_to_f16(x):
    pass


def convert_module_to_f32(x):
    pass


## go
class AttentionPool2d(nn.Module):
    """
    Adapted from CLIP: https://github.com/openai/CLIP/blob/main/clip/model.py
    """

    def __init__(
            self,
            spacial_dim: int,
            embed_dim: int,
            num_heads_channels: int,
            output_dim: int = None,
    ):
        super().__init__()
        self.positional_embedding = nn.Parameter(th.randn(embed_dim, spacial_dim ** 2 + 1) / embed_dim ** 0.5)
        self.qkv_proj = conv_nd(1, embed_dim, 3 * embed_dim, 1)
        self.c_proj = conv_nd(1, embed_dim, output_dim or embed_dim, 1)
        self.num_heads = embed_dim // num_heads_channels
        self.attention = QKVAttention(self.num_heads)

    def forward(self, x):
        b, c, *_spatial = x.shape
        x = x.reshape(b, c, -1)  # NC(HW)
        x = th.cat([x.mean(dim=-1, keepdim=True), x], dim=-1)  # NC(HW+1)
        x = x + self.positional_embedding[None, :, :].to(x.dtype)  # NC(HW+1)
        x = self.qkv_proj(x)
        x = self.attention(x)
        x = self.c_proj(x)
        return x[:, :, 0]


class TimestepBlock(nn.Module):
    """
    Any module where forward() takes timestep embeddings as a second argument.
    """

    @abstractmethod
    def forward(self, x, emb):
        """
        Apply the module to `x` given `emb` timestep embeddings.
        """


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """
    A sequential module that passes timestep embeddings to the children that
    support it as an extra input.
    """

    def forward(self, x, emb, context=None):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            elif isinstance(layer, SpatialTransformer):
                x = layer(x, context)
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

    def __init__(self, channels, use_conv, dims=2, out_channels=None, padding=1, cconv=False):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = conv_nd(dims, self.channels, self.out_channels, 3, padding=padding, cconv=cconv)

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


class TransposedUpsample(nn.Module):
    'Learned 2x upsampling without padding'

    def __init__(self, channels, out_channels=None, ks=5):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels

        self.up = nn.ConvTranspose2d(self.channels, self.out_channels, kernel_size=ks, stride=2)

    def forward(self, x):
        return self.up(x)


class Downsample(nn.Module):
    """
    A downsampling layer with an optional convolution.
    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 downsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None, padding=1, cconv=False):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = conv_nd(
                dims, self.channels, self.out_channels, 3, stride=stride, padding=padding, cconv=cconv
            )
        else:
            assert self.channels == self.out_channels
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)


class ResBlock(TimestepBlock):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    :param emb_channels: the number of timestep embedding channels.
    :param dropout: the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv: if True and out_channels is specified, use a spatial
        convolution instead of a smaller 1x1 convolution to change the
        channels in the skip connection.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param use_checkpoint: if True, use gradient checkpointing on this module.
    :param up: if True, use this block for upsampling.
    :param down: if True, use this block for downsampling.
    """

    def __init__(
            self,
            channels,
            emb_channels,
            dropout,
            out_channels=None,
            use_conv=False,
            use_scale_shift_norm=False,
            dims=2,
            use_checkpoint=False,
            up=False,
            down=False,
            cconv=False
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1, cconv=cconv),
        )

        self.updown = up or down

        if up:
            self.h_upd = Upsample(channels, False, dims, cconv=cconv)
            self.x_upd = Upsample(channels, False, dims, cconv=cconv)
        elif down:
            self.h_upd = Downsample(channels, False, dims, cconv=cconv)
            self.x_upd = Downsample(channels, False, dims, cconv=cconv)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1, cconv=cconv)
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1, cconv=cconv
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1, cconv=cconv)

    def forward(self, x, emb):
        """
        Apply the block to a Tensor, conditioned on a timestep embedding.
        :param x: an [N x C x ...] Tensor of features.
        :param emb: an [N x emb_channels] Tensor of timestep embeddings.
        :return: an [N x C x ...] Tensor of outputs.
        """
        return checkpoint(
            self._forward, (x, emb), self.parameters(), self.use_checkpoint
        )

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        return self.skip_connection(x) + h


class AttentionBlock(nn.Module):
    """
    An attention block that allows spatial positions to attend to each other.
    Originally ported from here, but adapted to the N-d case.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """

    def __init__(
            self,
            channels,
            num_heads=1,
            num_head_channels=-1,
            use_checkpoint=False,
            use_new_attention_order=False,
    ):
        super().__init__()
        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            assert (
                    channels % num_head_channels == 0
            ), f"q,k,v channels {channels} is not divisible by num_head_channels {num_head_channels}"
            self.num_heads = channels // num_head_channels
        self.use_checkpoint = use_checkpoint
        self.norm = normalization(channels)
        self.qkv = conv_nd(1, channels, channels * 3, 1)
        if use_new_attention_order:
            # split qkv before split heads
            self.attention = QKVAttention(self.num_heads)
        else:
            # split heads before split qkv
            self.attention = QKVAttentionLegacy(self.num_heads)

        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def forward(self, x):
        return checkpoint(self._forward, (x,), self.parameters(),
                          True)  # TODO: check checkpoint usage, is True # TODO: fix the .half call!!!
        # return pt_checkpoint(self._forward, x)  # pytorch

    def _forward(self, x):
        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)
        qkv = self.qkv(self.norm(x))
        h = self.attention(qkv)
        h = self.proj_out(h)
        return (x + h).reshape(b, c, *spatial)


def count_flops_attn(model, _x, y):
    """
    A counter for the `thop` package to count the operations in an
    attention operation.
    Meant to be used like:
        macs, params = thop.profile(
            model,
            inputs=(inputs, timestamps),
            custom_ops={QKVAttention: QKVAttention.count_flops},
        )
    """
    b, c, *spatial = y[0].shape
    num_spatial = int(np.prod(spatial))
    # We perform two matmuls with the same number of ops.
    # The first computes the weight matrix, the second computes
    # the combination of the value vectors.
    matmul_ops = 2 * b * (num_spatial ** 2) * c
    model.total_ops += th.DoubleTensor([matmul_ops])


class QKVAttentionLegacy(nn.Module):
    """
    A module which performs QKV attention. Matches legacy QKVAttention + input/ouput heads shaping
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.
        :param qkv: an [N x (H * 3 * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.reshape(bs * self.n_heads, ch * 3, length).split(ch, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum(
            "bct,bcs->bts", q * scale, k * scale
        )  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v)
        return a.reshape(bs, -1, length)

    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)


class QKVAttention(nn.Module):
    """
    A module which performs QKV attention and splits in a different order.
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.
        :param qkv: an [N x (3 * H * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum(
            "bct,bcs->bts",
            (q * scale).view(bs * self.n_heads, ch, length),
            (k * scale).view(bs * self.n_heads, ch, length),
        )  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v.reshape(bs * self.n_heads, ch, length))
        return a.reshape(bs, -1, length)

    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)

class UNetModel(nn.Module):
    """
    The full UNet model with attention and timestep embedding.
    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param num_res_blocks: number of residual blocks per downsample.
    :param attention_resolutions: a collection of downsample rates at which
        attention will take place. May be a set, list, or tuple.
        For example, if this contains 4, then at 4x downsampling, attention
        will be used.
    :param dropout: the dropout probability.
    :param channel_mult: channel multiplier for each level of the UNet.
    :param conv_resample: if True, use learned convolutions for upsampling and
        downsampling.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param num_classes: if specified (as an int), then this model will be
        class-conditional with `num_classes` classes.
    :param use_checkpoint: use gradient checkpointing to reduce memory usage.
    :param num_heads: the number of attention heads in each attention layer.
    :param num_heads_channels: if specified, ignore num_heads and instead use
                               a fixed channel width per attention head.
    :param num_heads_upsample: works with num_heads to set a different number
                               of heads for upsampling. Deprecated.
    :param use_scale_shift_norm: use a FiLM-like conditioning mechanism.
    :param resblock_updown: use residual blocks for up/downsampling.
    :param use_new_attention_order: use a different attention pattern for potentially
                                    increased efficiency.
    """

    def __init__(
            self,
            image_size,
            in_channels,
            model_channels,
            out_channels,
            num_res_blocks,
            attention_resolutions,
            dropout=0,
            channel_mult=(1, 2, 4, 8),
            conv_resample=True,
            dims=2,
            num_classes=None,
            use_checkpoint=False,
            use_fp16=False,
            num_heads=-1,
            num_head_channels=-1,
            num_heads_upsample=-1,
            use_scale_shift_norm=False,
            resblock_updown=False,
            use_new_attention_order=False,
            use_spatial_transformer=False,  # custom transformer support
            transformer_depth=1,  # custom transformer support
            context_dim=None,  # custom transformer support
            n_embed=None,  # custom support for prediction of discrete ids into codebook of first stage vq model
            legacy=True,
            lib_name='ldm'
    ):
        super().__init__()
        if use_spatial_transformer:
            assert context_dim is not None, 'Fool!! You forgot to include the dimension of your cross-attention conditioning...'
        if context_dim is not None:
            assert use_spatial_transformer, 'Fool!! You forgot to use the spatial transformer for your cross-attention conditioning...'
            from omegaconf.listconfig import ListConfig
            if type(context_dim) == ListConfig:
                context_dim = list(context_dim)

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        if num_heads == -1:
            assert num_head_channels != -1, 'Either num_heads or num_head_channels has to be set'

        if num_head_channels == -1:
            assert num_heads != -1, 'Either num_heads or num_head_channels has to be set'

        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.num_classes = num_classes
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.predict_codebook_ids = n_embed is not None
        self.cconv = lib_name in ['lidm', 'lidm_v0']

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        if self.num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, time_embed_dim)
        # add coordinates RSQ
        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels + 2, model_channels, 3, padding=1, cconv=self.cconv)
                )
            ]
        )
        self._feature_size = model_channels
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                        cconv=self.cconv
                    )
                ]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    if num_head_channels == -1:
                        dim_head = ch // num_heads
                    else:
                        num_heads = ch // num_head_channels
                        dim_head = num_head_channels
                    if legacy:
                        # num_heads = 1
                        dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=dim_head,
                            use_new_attention_order=use_new_attention_order,
                        ) if not use_spatial_transformer else SpatialTransformer(
                            ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                            cconv=self.cconv
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch, cconv=self.cconv
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        if num_head_channels == -1:
            dim_head = ch // num_heads
        else:
            num_heads = ch // num_head_channels
            dim_head = num_head_channels
        if legacy:
            # num_heads = 1
            dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
                cconv=self.cconv
            ),
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=dim_head,
                use_new_attention_order=use_new_attention_order,
            ) if not use_spatial_transformer else SpatialTransformer(
                ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
                cconv=self.cconv
            ),
        )
        self._feature_size += ch

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        time_embed_dim,
                        dropout,
                        out_channels=model_channels * mult,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                        cconv=self.cconv
                    )
                ]
                ch = model_channels * mult
                if ds in attention_resolutions:
                    if num_head_channels == -1:
                        dim_head = ch // num_heads
                    else:
                        num_heads = ch // num_head_channels
                        dim_head = num_head_channels
                    if legacy:
                        # num_heads = 1
                        dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads_upsample,
                            num_head_channels=dim_head,
                            use_new_attention_order=use_new_attention_order,
                        ) if not use_spatial_transformer else SpatialTransformer(
                            ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim
                        )
                    )
                if level and i == num_res_blocks:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            up=True,
                            cconv=self.cconv
                        )
                        if resblock_updown
                        else Upsample(ch, conv_resample, dims=dims, out_channels=out_ch, cconv=self.cconv)
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(dims, model_channels, out_channels, 3, padding=1, cconv=self.cconv)),
        )
        if self.predict_codebook_ids:
            self.id_predictor = nn.Sequential(
                normalization(ch),
                conv_nd(dims, model_channels, n_embed, 1, use_cconv=self.use_cconv),
                # nn.LogSoftmax(dim=1)  # change to cross_entropy and produce non-normalized logits
            )

    def convert_to_fp16(self):
        """
        Convert the torso of the model to float16.
        """
        self.input_blocks.apply(convert_module_to_f16)
        self.middle_block.apply(convert_module_to_f16)
        self.output_blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        """
        Convert the torso of the model to float32.
        """
        self.input_blocks.apply(convert_module_to_f32)
        self.middle_block.apply(convert_module_to_f32)
        self.output_blocks.apply(convert_module_to_f32)

    def forward(self, x, timesteps=None, context=None, y=None, **kwargs):
        """
        Apply the model to an input batch.
        :param x: an [N x C x ...] Tensor of inputs.
        :param timesteps: a 1-D batch of timesteps.
        :param context: conditioning plugged in via crossattn
        :param y: an [N] Tensor of labels, if class-conditional.
        :return: an [N x C x ...] Tensor of outputs.
        """

        # add coordinates RSQ
        b, _, h, w = x.shape
        device = x.device
        xs = th.linspace(0, 1, w, device=device)
        ys = th.linspace(0, 1, h, device=device)
        ys, xs = th.meshgrid(ys, xs, indexing='ij')
        coords = th.stack([xs, ys], dim=0).unsqueeze(0).repeat(b, 1, 1, 1)
        x = th.cat([x, coords], dim=1)

        assert (y is not None) == (
                self.num_classes is not None
        ), "must specify y if and only if the model is class-conditional"
        hs = []
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        emb = self.time_embed(t_emb)

        if self.num_classes is not None:
            assert y.shape == (x.shape[0],)
            emb = emb + self.label_emb(y)

        h = x.type(self.dtype)
        for module in self.input_blocks:
            h = module(h, emb, context)
            hs.append(h)
        h = self.middle_block(h, emb, context)
        for module in self.output_blocks:
            h = th.cat([h, hs.pop()], dim=1)
            h = module(h, emb, context)
        h = h.type(x.dtype)
        if self.predict_codebook_ids:
            return self.id_predictor(h)
        else:
            return self.out(h)

from mamba_ssm import Mamba

class MambaBlock(nn.Module):
    def __init__(self, channels, depth=2, d_state=16, expand=2):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.mamba = nn.ModuleList([
            Mamba(d_model=channels, d_state=d_state, expand=expand)
            for _ in range(depth)
        ])

    def forward(self, x):
        b, c, h, w = x.shape
        # Here c MUST match d_model passed to Mamba
        x_flat = x.flatten(2).transpose(1, 2)  # shape (b, hw, c)
        for layer in self.mamba:
            x_flat = layer(x_flat)
        x = x_flat.transpose(1, 2).reshape(b, c, h, w)
        return self.norm(x)

class MambaResBlock(ResBlock):
    """ResBlock whose inner conv pair is replaced by Mamba."""
    def __init__(self, *args, mamba_depth=1, d_state=16, expand=2, **kw):
        super().__init__(*args, **kw)
        c_out = self.out_channels            # channels after the first conv
        self.inner = nn.Sequential(          # replace conv-norm-SiLU-conv with Mamba
            MambaBlock(c_out, depth=mamba_depth,
                       d_state=d_state, expand=expand)
        )
        # delete original conv sequence so it isn't used
        del self.out_layers                  # or rename; just make sure forward() uses self.inner

    def _forward(self, x, emb):
        # identical to parent, except call self.inner instead of self.out_layers
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)

        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        h = h + emb_out
        h = self.inner(h)                    # << Mamba does the heavy lifting
        return self.skip_connection(x) + h


class UNet_Mamba(UNetModel):
    """
    UNetModel where AttentionBlocks are swapped for MambaBlock and ResBlocks
    are upgraded to MambaResBlock (only inner processing swapped).

    All width doubling/halving and sampling operations stay unchanged,
    so tensor shapes are preserved.
    """

    def __init__(self,
                 *args,
                 mamba_depth=1,
                 d_state=16,
                 expand=2,
                 **kwargs):
        super().__init__(*args, **kwargs)         # build vanilla UNet

        # helper that returns a Mamba-flavoured replacement for one child layer
        def _swap(layer):
            if isinstance(layer, AttentionBlock):
                c = layer.channels
                return MambaBlock(c,
                                  depth=mamba_depth,
                                  d_state=d_state,
                                  expand=expand)
            elif isinstance(layer, ResBlock):
                return MambaResBlock(
                    layer.channels,
                    layer.emb_channels,
                    layer.dropout,
                    out_channels=layer.out_channels,
                    use_conv=layer.use_conv,
                    use_scale_shift_norm=layer.use_scale_shift_norm,
                    dims=2,
                    up=layer.updown and isinstance(layer.h_upd, Upsample),
                    down=layer.updown and isinstance(layer.h_upd, Downsample),
                    mamba_depth=mamba_depth,
                    d_state=d_state,
                    expand=expand,
                )
            else:
                return layer

        # patch input, middle and output blocks in-place ----------------------
        self.input_blocks = nn.ModuleList(
            [TimestepEmbedSequential(*[_swap(l) for l in blk])
             for blk in self.input_blocks]
        )

        self.middle_block = TimestepEmbedSequential(
            *[_swap(l) for l in self.middle_block]
        )

        self.output_blocks = nn.ModuleList(
            [TimestepEmbedSequential(*[_swap(l) for l in blk])
             for blk in self.output_blocks]
        )


class MambaConv2D(nn.Module):
    """2D convolution replacement using Mamba for sequence modeling."""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, d_state=16, expand=2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding

        # Channel projection if needed
        if in_channels != out_channels:
            self.channel_proj = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.channel_proj = nn.Identity()

        self.mamba = Mamba(d_model=out_channels, d_state=d_state, expand=expand)

    def forward(self, x):
        b, c, h, w = x.shape

        # Channel projection first
        x = self.channel_proj(x)

        # Reshape for Mamba: (b, c, h, w) -> (b, h*w, c)
        x_seq = x.flatten(2).transpose(1, 2)

        # Apply Mamba
        x_seq = self.mamba(x_seq)

        # Reshape back: (b, h*w, c) -> (b, c, h, w)
        x = x_seq.transpose(1, 2).reshape(b, self.out_channels, h, w)

        return x


class MambaResBlock2(TimestepBlock):
    """
    ResBlock where 3x3 convolutions are replaced with Mamba layers,
    but attention blocks and overall structure remain unchanged.
    """
    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
        mamba_d_state=16,
        mamba_expand=2,
        cconv=False
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        # Replace first 3x3 conv with Mamba
        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            MambaConv2D(channels, self.out_channels, d_state=mamba_d_state, expand=mamba_expand),
        )

        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False, dims, cconv=cconv)
            self.x_upd = Upsample(channels, False, dims, cconv=cconv)
        elif down:
            self.h_upd = Downsample(channels, False, dims, cconv=cconv)
            self.x_upd = Downsample(channels, False, dims, cconv=cconv)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )

        # Replace second 3x3 conv with Mamba
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                MambaConv2D(self.out_channels, self.out_channels, d_state=mamba_d_state, expand=mamba_expand)
            ),
        )

        # Skip connection logic remains the same
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            # Keep this as regular conv since it's 3x3 spatial
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1, cconv=cconv
            )
        else:
            # Keep this as regular conv since it's 1x1 projection
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1, cconv=cconv)

    def forward(self, x, emb):
        return checkpoint(
            self._forward, (x, emb), self.parameters(), self.use_checkpoint
        )

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)

        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)

        return self.skip_connection(x) + h


class UNet_Mamba2(UNetModel):
    """
    UNet where only ResBlock convolutions are replaced with Mamba layers.
    AttentionBlocks are kept unchanged for positional information learning.
    """

    def __init__(self, *args, mamba_d_state=16, mamba_expand=2, **kwargs):
        super().__init__(*args, **kwargs)

        def _swap_resblock_only(layer):
            """Only replace ResBlocks with MambaResBlock2, keep everything else unchanged."""
            if isinstance(layer, ResBlock):
                return MambaResBlock2(
                    layer.channels,
                    layer.emb_channels,
                    layer.dropout,
                    out_channels=layer.out_channels,
                    use_conv=layer.use_conv,
                    use_scale_shift_norm=layer.use_scale_shift_norm,
                    dims=2,
                    use_checkpoint=layer.use_checkpoint,
                    up=layer.updown and isinstance(layer.h_upd, Upsample),
                    down=layer.updown and isinstance(layer.h_upd, Downsample),
                    mamba_d_state=mamba_d_state,
                    mamba_expand=mamba_expand,
                    cconv=self.cconv
                )
            else:
                # Keep AttentionBlocks, SpatialTransformers, and all other layers unchanged
                return layer

        # Apply replacement to all blocks
        self.input_blocks = nn.ModuleList([
            TimestepEmbedSequential(*[_swap_resblock_only(l) for l in blk])
            for blk in self.input_blocks
        ])

        self.middle_block = TimestepEmbedSequential(
            *[_swap_resblock_only(l) for l in self.middle_block]
        )

        self.output_blocks = nn.ModuleList([
            TimestepEmbedSequential(*[_swap_resblock_only(l) for l in blk])
            for blk in self.output_blocks
        ])


def zigzag_flatten(x, direction='horizontal'):
    """
    Flatten tensor using true zigzag (serpentine) ordering.

    Args:
        x: tensor of shape (batch, channels, height, width)
        direction: 'horizontal' (row-wise zigzag) or 'vertical' (column-wise zigzag)

    Returns:
        tensor of shape (batch, height*width, channels) with zigzag ordering
    """
    b, c, h, w = x.shape

    if direction == 'horizontal':
        # Create zigzag indices for row-wise scanning
        indices = []
        for i in range(h):
            if i % 2 == 0:  # Even rows: left to right
                indices.extend([(i, j) for j in range(w)])
            else:  # Odd rows: right to left
                indices.extend([(i, j) for j in range(w-1, -1, -1)])
    else:  # vertical
        # Create zigzag indices for column-wise scanning
        indices = []
        for j in range(w):
            if j % 2 == 0:  # Even columns: top to bottom
                indices.extend([(i, j) for i in range(h)])
            else:  # Odd columns: bottom to top
                indices.extend([(i, j) for i in range(h-1, -1, -1)])

    # Convert to tensor indices
    row_indices = th.tensor([idx[0] for idx in indices], device=x.device)
    col_indices = th.tensor([idx[1] for idx in indices], device=x.device)

    # Gather in zigzag order
    x_zigzag = x[:, :, row_indices, col_indices]  # (b, c, h*w)
    x_zigzag = x_zigzag.transpose(1, 2)  # (b, h*w, c)

    return x_zigzag


def zigzag_unflatten(x_flat, h, w, direction='horizontal'):
    """
    Unflatten zigzag-ordered sequence back to 2D spatial tensor.

    Args:
        x_flat: tensor of shape (batch, height*width, channels)
        h: height
        w: width
        direction: 'horizontal' or 'vertical' (must match the flattening direction)

    Returns:
        tensor of shape (batch, channels, height, width)
    """
    b, hw, c = x_flat.shape
    assert hw == h * w, f"Sequence length {hw} doesn't match spatial dimensions {h}x{w}"

    # Create the same zigzag indices as in flattening
    if direction == 'horizontal':
        indices = []
        for i in range(h):
            if i % 2 == 0:  # Even rows: left to right
                indices.extend([(i, j) for j in range(w)])
            else:  # Odd rows: right to left
                indices.extend([(i, j) for j in range(w-1, -1, -1)])
    else:  # vertical
        indices = []
        for j in range(w):
            if j % 2 == 0:  # Even columns: top to bottom
                indices.extend([(i, j) for i in range(h)])
            else:  # Odd columns: bottom to top
                indices.extend([(i, j) for i in range(h-1, -1, -1)])

    # Create output tensor
    x_2d = th.zeros(b, c, h, w, device=x_flat.device, dtype=x_flat.dtype)

    # Fill in zigzag order
    for seq_idx, (row, col) in enumerate(indices):
        # x_flat[:, seq_idx, :] has shape (b, c)
        # x_2d[:, :, row, col] expects shape (b, c)
        x_2d[:, :, row, col] = x_flat[:, seq_idx, :]  # No transpose needed!

    return x_2d


class CoordPositionalEmbedding(nn.Module):
    """Learnable positional embedding based on normalized coordinates."""
    def __init__(self, channels, max_height=64, max_width=64):
        super().__init__()
        self.channels = channels
        self.max_height = max_height
        self.max_width = max_width

        # Project (x,y) coordinates (2 channels) into desired embedding dimension
        self.coord_proj = nn.Sequential(
            nn.Conv2d(2, channels // 2, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(channels // 2, channels, kernel_size=1)
        )

    def forward(self, height, width, device):
        """Generate positional embeddings for given spatial dimensions."""
        ys = th.linspace(0, 1, height, device=device)
        xs = th.linspace(0, 1, width, device=device)
        ys, xs = th.meshgrid(ys, xs, indexing='ij')
        coords = th.stack([xs, ys], dim=0).unsqueeze(0)  # shape (1, 2, h, w)
        pos_embedding = self.coord_proj(coords)  # (1, channels, h, w)
        return pos_embedding


class MambaConv2DWithPos(nn.Module):
    """2D convolution replacement using Mamba with positional embeddings and zigzag scanning."""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1,
                 d_state=16, expand=2, use_zigzag=True, zigzag_direction='horizontal'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.use_zigzag = use_zigzag
        self.zigzag_direction = zigzag_direction

        # Channel projection if needed
        if in_channels != out_channels:
            self.channel_proj = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.channel_proj = nn.Identity()

        # Positional embedding
        self.pos_embedding = CoordPositionalEmbedding(out_channels)

        self.mamba = Mamba(d_model=out_channels, d_state=d_state, expand=expand)

    def forward(self, x):
        b, c, h, w = x.shape

        # Channel projection first
        x = self.channel_proj(x)

        # Add positional embeddings
        pos_emb = self.pos_embedding(h, w, x.device)
        x = x + pos_emb

        # Reshape for Mamba with optional zigzag
        if self.use_zigzag:
            x_seq = zigzag_flatten(x, direction=self.zigzag_direction)
        else:
            x_seq = x.flatten(2).transpose(1, 2)

        # Apply Mamba
        x_seq = self.mamba(x_seq)

        # Reshape back
        if self.use_zigzag:
            x = zigzag_unflatten(x_seq, h, w, direction=self.zigzag_direction)
        else:
            x = x_seq.transpose(1, 2).reshape(b, self.out_channels, h, w)

        return x


class MambaResBlock3(TimestepBlock):
    """
    Enhanced ResBlock with Mamba layers, positional embeddings, and zigzag scanning.
    Combines conv-mamba hybrid approach for better local-global modeling.
    """
    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
        mamba_d_state=16,
        mamba_expand=2,
        use_zigzag=True,
        zigzag_direction='horizontal',
        cconv=False
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        # Hybrid approach: conv + mamba
        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            # First do a regular conv to preserve spatial locality
            conv_nd(dims, channels, self.out_channels, 3, padding=1, cconv=cconv),
        )

        # Mamba layer with positional embeddings and zigzag
        self.mamba_layer = MambaConv2DWithPos(
            self.out_channels,
            self.out_channels,
            d_state=mamba_d_state,
            expand=mamba_expand,
            use_zigzag=use_zigzag,
            zigzag_direction=zigzag_direction
        )

        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False, dims, cconv=cconv)
            self.x_upd = Upsample(channels, False, dims, cconv=cconv)
        elif down:
            self.h_upd = Downsample(channels, False, dims, cconv=cconv)
            self.x_upd = Downsample(channels, False, dims, cconv=cconv)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )

        # Second processing layer with normalization and dropout
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(nn.Conv2d(self.out_channels, self.out_channels, 1)),  # 1x1 conv for final projection
        )

        # Skip connection logic remains the same
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1, cconv=cconv
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1, cconv=cconv)

    def forward(self, x, emb):
        return checkpoint(
            self._forward, (x, emb), self.parameters(), self.use_checkpoint
        )

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)

        # Store residual after conv
        conv_residual = h

        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out

        # Apply Mamba with positional embeddings and zigzag
        h = self.mamba_layer(h)

        # Add conv residual for better gradient flow
        h = h + conv_residual

        # Final processing
        h = self.out_layers(h)

        return self.skip_connection(x) + h


class UNet_Mamba3(UNetModel):
    """
    Enhanced UNet with Mamba layers featuring:
    1. Explicit positional embeddings based on normalized coordinates
    2. Zigzag scanning for better spatial sequence modeling
    3. Conv-Mamba hybrid blocks for local-global modeling
    4. Preserved attention blocks for spatial relationships
    """

    def __init__(self, *args, mamba_d_state=16, mamba_expand=2,
                 use_zigzag=True, zigzag_direction='horizontal', **kwargs):
        super().__init__(*args, **kwargs)

        self.use_zigzag = use_zigzag
        self.zigzag_direction = zigzag_direction

        def _swap_resblock_only(layer, layer_idx=0):
            """Replace ResBlocks with MambaResBlock3, keep everything else unchanged."""
            if isinstance(layer, ResBlock):
                # Alternate zigzag direction between layers for diversity
                current_direction = 'horizontal' if (layer_idx % 2 == 0) else 'vertical'
                return MambaResBlock3(
                    layer.channels,
                    layer.emb_channels,
                    layer.dropout,
                    out_channels=layer.out_channels,
                    use_conv=layer.use_conv,
                    use_scale_shift_norm=layer.use_scale_shift_norm,
                    dims=2,
                    use_checkpoint=layer.use_checkpoint,
                    up=layer.updown and isinstance(layer.h_upd, Upsample),
                    down=layer.updown and isinstance(layer.h_upd, Downsample),
                    mamba_d_state=mamba_d_state,
                    mamba_expand=mamba_expand,
                    use_zigzag=use_zigzag,
                    zigzag_direction=current_direction,
                    cconv=self.cconv
                )
            else:
                # Keep AttentionBlocks, SpatialTransformers, and all other layers unchanged
                return layer

        # Apply replacement to all blocks with layer indexing for direction alternation
        self.input_blocks = nn.ModuleList([
            TimestepEmbedSequential(*[_swap_resblock_only(l, i) for i, l in enumerate(blk)])
            for blk in self.input_blocks
        ])

        self.middle_block = TimestepEmbedSequential(
            *[_swap_resblock_only(l, i) for i, l in enumerate(self.middle_block)]
        )

        self.output_blocks = nn.ModuleList([
            TimestepEmbedSequential(*[_swap_resblock_only(l, i) for i, l in enumerate(blk)])
            for blk in self.output_blocks
        ])


class ZigzagScanner:
    """
    Implements 8 different zigzag scanning patterns for spatial sequences as proposed in ZigMa paper.
    Provides heterogeneous layerwise scan with zero parameter overhead.
    """

    def __init__(self):
        # Cache for computed indices to avoid recomputation
        self._cache = {}

    def _get_cache_key(self, h, w, pattern_id):
        return f"{h}x{w}_p{pattern_id}"

    def _horizontal_lr(self, h, w):
        """Pattern 0: Horizontal zigzag starting left-to-right."""
        indices = []
        for i in range(h):
            if i % 2 == 0:  # Even rows: left to right
                indices.extend([(i, j) for j in range(w)])
            else:  # Odd rows: right to left
                indices.extend([(i, j) for j in range(w-1, -1, -1)])
        return indices

    def _vertical_tb(self, h, w):
        """Pattern 1: Vertical zigzag starting top-to-bottom."""
        indices = []
        for j in range(w):
            if j % 2 == 0:  # Even columns: top to bottom
                indices.extend([(i, j) for i in range(h)])
            else:  # Odd columns: bottom to top
                indices.extend([(i, j) for i in range(h-1, -1, -1)])
        return indices

    def _diagonal_tlbr(self, h, w):
        """Pattern 2: Diagonal zigzag from top-left to bottom-right."""
        indices = []
        # Traverse diagonals from top-left to bottom-right
        for d in range(h + w - 1):
            diagonal = []
            for i in range(h):
                j = d - i
                if 0 <= j < w:
                    diagonal.append((i, j))
            # Alternate direction for each diagonal
            if d % 2 == 1:
                diagonal.reverse()
            indices.extend(diagonal)
        return indices

    def _diagonal_trbl(self, h, w):
        """Pattern 3: Anti-diagonal zigzag from top-right to bottom-left."""
        indices = []
        # Traverse diagonals from top-right to bottom-left
        for d in range(h + w - 1):
            diagonal = []
            for i in range(h):
                j = w - 1 - (d - i)
                if 0 <= j < w:
                    diagonal.append((i, j))
            # Alternate direction for each diagonal
            if d % 2 == 1:
                diagonal.reverse()
            indices.extend(diagonal)
        return indices

    def _horizontal_rl(self, h, w):
        """Pattern 4: Horizontal zigzag starting right-to-left."""
        indices = []
        for i in range(h):
            if i % 2 == 0:  # Even rows: right to left
                indices.extend([(i, j) for j in range(w-1, -1, -1)])
            else:  # Odd rows: left to right
                indices.extend([(i, j) for j in range(w)])
        return indices

    def _vertical_bt(self, h, w):
        """Pattern 5: Vertical zigzag starting bottom-to-top."""
        indices = []
        for j in range(w):
            if j % 2 == 0:  # Even columns: bottom to top
                indices.extend([(i, j) for i in range(h-1, -1, -1)])
            else:  # Odd columns: top to bottom
                indices.extend([(i, j) for i in range(h)])
        return indices

    def _spiral_in(self, h, w):
        """Pattern 6: Spiral inward from edges."""
        indices = []
        top, bottom, left, right = 0, h-1, 0, w-1

        while top <= bottom and left <= right:
            # Right
            for j in range(left, right + 1):
                indices.append((top, j))
            top += 1

            # Down
            for i in range(top, bottom + 1):
                indices.append((i, right))
            right -= 1

            # Left
            if top <= bottom:
                for j in range(right, left - 1, -1):
                    indices.append((bottom, j))
                bottom -= 1

            # Up
            if left <= right:
                for i in range(bottom, top - 1, -1):
                    indices.append((i, left))
                left += 1

        return indices

    def _spiral_out(self, h, w):
        """Pattern 7: Spiral outward from center."""
        # Start from center and spiral outward
        center_i, center_j = h // 2, w // 2
        indices = [(center_i, center_j)]
        visited = {(center_i, center_j)}

        # Directions: right, down, left, up
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        dir_idx = 0
        steps = 1

        while len(indices) < h * w:
            for _ in range(2):  # Each step size is used twice
                for _ in range(steps):
                    di, dj = directions[dir_idx]
                    center_i += di
                    center_j += dj
                    if 0 <= center_i < h and 0 <= center_j < w and (center_i, center_j) not in visited:
                        indices.append((center_i, center_j))
                        visited.add((center_i, center_j))
                dir_idx = (dir_idx + 1) % 4
            steps += 1

        # Add any remaining positions
        for i in range(h):
            for j in range(w):
                if (i, j) not in visited:
                    indices.append((i, j))

        return indices[:h*w]  # Ensure exact length

    def get_indices(self, h, w, pattern_id):
        """Get flattening indices for given pattern with caching."""
        cache_key = self._get_cache_key(h, w, pattern_id)
        if cache_key in self._cache:
            return self._cache[cache_key]

        pattern_id = pattern_id % 8  # Ensure we cycle through 8 patterns

        pattern_funcs = [
            self._horizontal_lr,    # 0
            self._vertical_tb,      # 1
            self._diagonal_tlbr,    # 2
            self._diagonal_trbl,    # 3
            self._horizontal_rl,    # 4
            self._vertical_bt,      # 5
            self._spiral_in,        # 6
            self._spiral_out        # 7
        ]

        indices = pattern_funcs[pattern_id](h, w)
        self._cache[cache_key] = indices
        return indices

    @th.compile
    def arrange(self, x, pattern_id):
        """Arrange 2D tensor to 1D sequence using specified pattern."""
        b, c, h, w = x.shape
        indices = self.get_indices(h, w, pattern_id)

        # Convert to tensor indices
        row_indices = th.tensor([idx[0] for idx in indices], device=x.device)
        col_indices = th.tensor([idx[1] for idx in indices], device=x.device)

        # Gather in pattern order
        x_seq = x[:, :, row_indices, col_indices]  # (b, c, h*w)
        x_seq = x_seq.transpose(1, 2)  # (b, h*w, c)

        return x_seq

    @th.compile
    def rearrange_back(self, x_seq, h, w, pattern_id):
        """Rearrange 1D sequence back to 2D using inverse of pattern."""
        b, hw, c = x_seq.shape
        assert hw == h * w, f"Sequence length {hw} doesn't match spatial dimensions {h}x{w}"

        indices = self.get_indices(h, w, pattern_id)

        # Create output tensor
        x_2d = th.zeros(b, c, h, w, device=x_seq.device, dtype=x_seq.dtype)

        # Fill in pattern order
        for seq_idx, (row, col) in enumerate(indices):
            x_2d[:, :, row, col] = x_seq[:, seq_idx, :]

        return x_2d


class MambaConv2DWithPosPlus(nn.Module):
    """
    Enhanced 2D convolution replacement using Mamba with positional embeddings
    and layer-aware zigzag scanning from ZigMa paper.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1,
                 d_state=16, expand=2, layer_idx=0, use_zigzag=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.layer_idx = layer_idx
        self.use_zigzag = use_zigzag

        # Channel projection if needed
        if in_channels != out_channels:
            self.channel_proj = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.channel_proj = nn.Identity()

        # Positional embedding (reuse from UNet_Mamba3)
        self.pos_embedding = CoordPositionalEmbedding(out_channels)

        # Zigzag scanner for 8-pattern scanning
        self.scanner = ZigzagScanner()

        self.mamba = Mamba(d_model=out_channels, d_state=d_state, expand=expand)

    def forward(self, x):
        b, c, h, w = x.shape

        # Channel projection first
        x = self.channel_proj(x)

        # Add positional embeddings
        pos_emb = self.pos_embedding(h, w, x.device)
        x = x + pos_emb

        # Reshape for Mamba with layer-aware pattern selection
        if self.use_zigzag:
            pattern_id = self.layer_idx % 8  # Cycle through 8 patterns
            x_seq = self.scanner.arrange(x, pattern_id)
        else:
            x_seq = x.flatten(2).transpose(1, 2)

        # Apply Mamba
        x_seq = self.mamba(x_seq)

        # Reshape back
        if self.use_zigzag:
            pattern_id = self.layer_idx % 8
            x = self.scanner.rearrange_back(x_seq, h, w, pattern_id)
        else:
            x = x_seq.transpose(1, 2).reshape(b, self.out_channels, h, w)

        return x


class MambaResBlockPlus(TimestepBlock):
    """
    Enhanced ResBlock with Mamba layers, positional embeddings, and 8-pattern zigzag scanning.
    Implements the heterogeneous layerwise scan from ZigMa paper.
    """
    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
        mamba_d_state=16,
        mamba_expand=2,
        layer_idx=0,  # New parameter for layer-aware scanning
        use_zigzag=True,
        cconv=False
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm
        self.layer_idx = layer_idx

        # Hybrid approach: conv + mamba
        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            # First do a regular conv to preserve spatial locality
            conv_nd(dims, channels, self.out_channels, 3, padding=1, cconv=cconv),
        )

        # Enhanced Mamba layer with layer-aware pattern selection
        self.mamba_layer = MambaConv2DWithPosPlus(
            self.out_channels,
            self.out_channels,
            d_state=mamba_d_state,
            expand=mamba_expand,
            layer_idx=layer_idx,
            use_zigzag=use_zigzag
        )

        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False, dims, cconv=cconv)
            self.x_upd = Upsample(channels, False, dims, cconv=cconv)
        elif down:
            self.h_upd = Downsample(channels, False, dims, cconv=cconv)
            self.x_upd = Downsample(channels, False, dims, cconv=cconv)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )

        # Second processing layer with normalization and dropout
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(nn.Conv2d(self.out_channels, self.out_channels, 1)),
        )

        # Skip connection logic remains the same
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1, cconv=cconv
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1, cconv=cconv)

    def forward(self, x, emb):
        return checkpoint(
            self._forward, (x, emb), self.parameters(), self.use_checkpoint
        )

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)

        # Store residual after conv
        conv_residual = h

        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out

        # Apply Mamba with layer-aware 8-pattern zigzag scanning
        h = self.mamba_layer(h)

        # Add conv residual for better gradient flow
        h = h + conv_residual

        # Final processing
        h = self.out_layers(h)

        return self.skip_connection(x) + h


class UNet_Mamba3_Plus(UNetModel):
    """
    Advanced UNet with Mamba layers featuring:
    1. Explicit positional embeddings based on normalized coordinates
    2. Heterogeneous layerwise zigzag scanning with 8 distinct patterns (ZigMa paper)
    3. Conv-Mamba hybrid blocks for local-global modeling
    4. Preserved attention blocks for spatial relationships
    5. Zero-parameter overhead spatial scanning mechanism
    """

    def __init__(self, *args, mamba_d_state=16, mamba_expand=2,
                 use_zigzag=True, **kwargs):
        super().__init__(*args, **kwargs)

        self.use_zigzag = use_zigzag
        self.layer_counter = 0  # Global layer counter for pattern selection

        def _swap_resblock_only(layer):
            """Replace ResBlocks with MambaResBlockPlus, keep everything else unchanged."""
            if isinstance(layer, ResBlock):
                current_layer_idx = self.layer_counter
                self.layer_counter += 1

                return MambaResBlockPlus(
                    layer.channels,
                    layer.emb_channels,
                    layer.dropout,
                    out_channels=layer.out_channels,
                    use_conv=layer.use_conv,
                    use_scale_shift_norm=layer.use_scale_shift_norm,
                    dims=2,
                    use_checkpoint=layer.use_checkpoint,
                    up=layer.updown and isinstance(layer.h_upd, Upsample),
                    down=layer.updown and isinstance(layer.h_upd, Downsample),
                    mamba_d_state=mamba_d_state,
                    mamba_expand=mamba_expand,
                    layer_idx=current_layer_idx,  # Each layer gets unique index
                    use_zigzag=use_zigzag,
                    cconv=self.cconv
                )
            else:
                # Keep AttentionBlocks, SpatialTransformers, and all other layers unchanged
                return layer

        # Apply replacement to all blocks with global layer indexing
        self.input_blocks = nn.ModuleList([
            TimestepEmbedSequential(*[_swap_resblock_only(l) for l in blk])
            for blk in self.input_blocks
        ])

        self.middle_block = TimestepEmbedSequential(
            *[_swap_resblock_only(l) for l in self.middle_block]
        )

        self.output_blocks = nn.ModuleList([
            TimestepEmbedSequential(*[_swap_resblock_only(l) for l in blk])
            for blk in self.output_blocks
        ])


# =============================================================================
# UNet_Mamba4 Variants - MambaVision-Inspired Architectures
# =============================================================================

class StageAwareMambaBlock(nn.Module):
    """
    MambaVision-inspired block that can operate in different modes based on stage.
    Early stages: Conv-heavy with Mamba for global context
    Later stages: Attention-heavy for fine details
    """
    def __init__(self, channels, stage_idx, d_state=16, expand=2, use_conv_mode=False):
        super().__init__()
        self.channels = channels
        self.stage_idx = stage_idx
        self.use_conv_mode = use_conv_mode

        if use_conv_mode:
            # Early stages: Use depthwise separable conv like MambaVision
            self.conv = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                nn.BatchNorm2d(channels),
                nn.SiLU(),
                nn.Conv2d(channels, channels, 1),
                nn.BatchNorm2d(channels)
            )
        else:
            # Later stages: Use Mamba for global modeling
            self.norm = nn.GroupNorm(8, channels)
            self.mamba = Mamba(d_model=channels, d_state=d_state, expand=expand)

    def forward(self, x):
        if self.use_conv_mode:
            return x + self.conv(x)
        else:
            b, c, h, w = x.shape
            # Flatten and apply Mamba
            x_flat = x.flatten(2).transpose(1, 2)
            x_flat = self.mamba(x_flat)
            x_out = x_flat.transpose(1, 2).reshape(b, c, h, w)
            return x + self.norm(x_out)


class MambaVisionResBlock(TimestepBlock):
    """
    ResBlock inspired by MambaVision's hierarchical design.
    Combines local convolutions with global Mamba modeling and positional embeddings.
    """
    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
        stage_idx=0,
        mamba_d_state=16,
        mamba_expand=2,
        cconv=False
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm
        self.stage_idx = stage_idx

        # First convolution path
        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1, cconv=cconv),
        )

        # Positional embedding (proven helpful in your experiments)
        self.pos_embedding = CoordPositionalEmbedding(self.out_channels)

        # Stage-aware processing: conv for early stages, Mamba for later stages
        use_conv_mode = stage_idx < 2  # First two stages use conv
        self.stage_block = StageAwareMambaBlock(
            self.out_channels,
            stage_idx,
            d_state=mamba_d_state,
            expand=mamba_expand,
            use_conv_mode=use_conv_mode
        )

        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False, dims, cconv=cconv)
            self.x_upd = Upsample(channels, False, dims, cconv=cconv)
        elif down:
            self.h_upd = Downsample(channels, False, dims, cconv=cconv)
            self.x_upd = Downsample(channels, False, dims, cconv=cconv)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )

        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1, cconv=cconv))
        )

        # Skip connection
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 3, padding=1, cconv=cconv)
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1, cconv=cconv)

    def forward(self, x, emb):
        return checkpoint(self._forward, (x, emb), self.parameters(), self.use_checkpoint)

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)

        # Add positional embeddings
        b, c, height, width = h.shape
        pos_emb = self.pos_embedding(height, width, h.device)
        h = h + pos_emb

        # Apply stage-aware processing
        h_global = self.stage_block(h)

        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h_global) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h_global + emb_out
            h = self.out_layers(h)

        return self.skip_connection(x) + h


class MambaVisionLayer(nn.Module):
    """
    Direct adaptation of MambaVision layer for UNet context.
    Combines Mamba SSM with optional transformer blocks.
    """
    def __init__(
        self,
        dim,
        depth=3,
        num_heads=8,
        window_size=7,
        mlp_ratio=4.0,
        drop_path=0.1,
        use_transformer=True,
        d_state=16,
        mamba_expand=2
    ):
        super().__init__()
        self.dim = dim
        self.depth = depth

        # Build blocks similar to MambaVision
        self.blocks = nn.ModuleList()
        for i in range(depth):
            if use_transformer and i >= depth // 2:
                # Use attention in later half
                self.blocks.append(nn.Sequential(
                    nn.GroupNorm(1, dim),
                    nn.MultiheadAttention(dim, num_heads, batch_first=True),
                    nn.Dropout(drop_path)
                ))
            else:
                # Use Mamba in early half
                self.blocks.append(nn.Sequential(
                    nn.GroupNorm(1, dim),
                    Mamba(d_model=dim, d_state=d_state, expand=mamba_expand),
                    nn.Dropout(drop_path)
                ))

    def forward(self, x):
        b, c, h, w = x.shape

        for blk in self.blocks:
            # Reshape for sequence processing
            x_seq = x.flatten(2).transpose(1, 2)  # (b, h*w, c)

            if isinstance(blk[1], nn.MultiheadAttention):
                # Attention path
                residual = x_seq
                x_seq = blk[0](x_seq.transpose(1, 2)).transpose(1, 2)  # norm
                x_seq, _ = blk[1](x_seq, x_seq, x_seq)
                x_seq = blk[2](x_seq) + residual  # dropout + residual
            else:
                # Mamba path
                residual = x_seq
                x_seq = blk[0](x_seq.transpose(1, 2)).transpose(1, 2)  # norm
                x_seq = blk[1](x_seq)
                x_seq = blk[2](x_seq) + residual  # dropout + residual

            # Reshape back
            x = x_seq.transpose(1, 2).reshape(b, c, h, w)

        return x


class MambaVisionResBlock2(TimestepBlock):
    """
    ResBlock using MambaVision layer design with positional embeddings.
    """
    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
        depth=2,
        window_size=7,
        use_transformer=True,
        cconv=False,
        **kwargs
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        # Initial projection
        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1, cconv=cconv),
        )

        # Positional embedding
        self.pos_embedding = CoordPositionalEmbedding(self.out_channels)

        # MambaVision layer
        self.mamba_vision = MambaVisionLayer(
            dim=self.out_channels,
            depth=depth,
            num_heads=max(1, self.out_channels // 64),  # Adaptive heads
            window_size=window_size,
            use_transformer=use_transformer
        )

        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False, dims, cconv=cconv)
            self.x_upd = Upsample(channels, False, dims, cconv=cconv)
        elif down:
            self.h_upd = Downsample(channels, False, dims, cconv=cconv)
            self.x_upd = Downsample(channels, False, dims, cconv=cconv)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(emb_channels, 2 * self.out_channels if use_scale_shift_norm else self.out_channels),
        )

        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1, cconv=cconv))
        )

        # Skip connection
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1, cconv=cconv)

    def forward(self, x, emb):
        return checkpoint(self._forward, (x, emb), self.parameters(), self.use_checkpoint)

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)

        # Add positional embeddings
        b, c, height, width = h.shape
        pos_emb = self.pos_embedding(height, width, h.device)
        h = h + pos_emb

        # Apply MambaVision layer
        h = self.mamba_vision(h)

        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)

        return self.skip_connection(x) + h


class BidirectionalMamba(nn.Module):
    """
    Bidirectional Mamba processing for better feature capture.
    Processes sequences in both forward and backward directions.
    """
    def __init__(self, d_model, d_state=16, expand=2):
        super().__init__()
        self.mamba_forward = Mamba(d_model=d_model, d_state=d_state, expand=expand)
        self.mamba_backward = Mamba(d_model=d_model, d_state=d_state, expand=expand)
        self.fusion = nn.Linear(d_model * 2, d_model)

    def forward(self, x):
        # x: (B, L, D)
        x_forward = self.mamba_forward(x)
        x_backward = self.mamba_backward(x.flip(dims=[1])).flip(dims=[1])
        x_bi = th.cat([x_forward, x_backward], dim=-1)
        return self.fusion(x_bi)


class LocalGlobalMambaBlock(nn.Module):
    """
    Combines local convolution features with global Mamba features.
    """
    def __init__(self, channels, d_state=16, expand=2, kernel_size=3):
        super().__init__()
        self.channels = channels

        # Local path: depth-wise convolution
        self.local_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, padding=kernel_size//2, groups=channels),
            nn.BatchNorm2d(channels),
            nn.SiLU()
        )

        # Global path: bidirectional Mamba
        self.global_mamba = BidirectionalMamba(channels, d_state, expand)

        # Feature fusion
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.shape

        # Local features
        local_feat = self.local_conv(x)

        # Global features via Mamba
        x_seq = x.flatten(2).transpose(1, 2)
        global_feat = self.global_mamba(x_seq)
        global_feat = global_feat.transpose(1, 2).reshape(b, c, h, w)

        # Adaptive fusion
        combined = th.cat([local_feat, global_feat], dim=1)
        gate = self.fusion_gate(combined)

        return local_feat * gate + global_feat * (1 - gate)


class MambaResBlock_BiDirectional(TimestepBlock):
    """
    ResBlock with bidirectional Mamba and local-global fusion.
    """
    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
        mamba_d_state=16,
        mamba_expand=2,
        cconv=False
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        # Initial projection
        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1, cconv=cconv),
        )

        # Positional embedding
        self.pos_embedding = CoordPositionalEmbedding(self.out_channels)

        # Local-global fusion block
        self.local_global_block = LocalGlobalMambaBlock(
            self.out_channels,
            d_state=mamba_d_state,
            expand=mamba_expand
        )

        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False, dims, cconv=cconv)
            self.x_upd = Upsample(channels, False, dims, cconv=cconv)
        elif down:
            self.h_upd = Downsample(channels, False, dims, cconv=cconv)
            self.x_upd = Downsample(channels, False, dims, cconv=cconv)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(emb_channels, 2 * self.out_channels if use_scale_shift_norm else self.out_channels),
        )

        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1, cconv=cconv))
        )

        # Skip connection
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 3, padding=1, cconv=cconv)
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1, cconv=cconv)

    def forward(self, x, emb):
        return checkpoint(self._forward, (x, emb), self.parameters(), self.use_checkpoint)

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)

        # Add positional embeddings
        b, c, height, width = h.shape
        pos_emb = self.pos_embedding(height, width, h.device)
        h = h + pos_emb

        # Apply local-global fusion
        h = self.local_global_block(h)

        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)

        return self.skip_connection(x) + h


class UNet_Mamba4_V1(UNetModel):
    """
    Stage-aware UNet with MambaVision philosophy.
    Uses convolution in early stages and Mamba in later stages.
    """
    def __init__(self, *args, mamba_d_state=16, mamba_expand=2, **kwargs):
        super().__init__(*args, **kwargs)

        # Calculate stage indices based on channel multipliers
        stage_map = {}
        stage_idx = 0
        for i, mult in enumerate(self.channel_mult):
            stage_map[mult] = stage_idx
            stage_idx += 1

        def _get_stage_idx(layer):
            """Determine stage index based on layer channels."""
            if hasattr(layer, 'out_channels'):
                for mult in self.channel_mult:
                    if layer.out_channels == self.model_channels * mult:
                        return stage_map.get(mult, 0)
            return 0

        def _swap_resblock(layer):
            if isinstance(layer, ResBlock):
                stage_idx = _get_stage_idx(layer)
                return MambaVisionResBlock(
                    layer.channels,
                    layer.emb_channels,
                    layer.dropout,
                    out_channels=layer.out_channels,
                    use_conv=layer.use_conv,
                    use_scale_shift_norm=layer.use_scale_shift_norm,
                    dims=2,
                    use_checkpoint=layer.use_checkpoint,
                    up=layer.updown and isinstance(layer.h_upd, Upsample),
                    down=layer.updown and isinstance(layer.h_upd, Downsample),
                    stage_idx=stage_idx,
                    mamba_d_state=mamba_d_state,
                    mamba_expand=mamba_expand,
                    cconv=getattr(self, 'cconv', False)
                )
            else:
                return layer

        # Apply replacements
        self.input_blocks = nn.ModuleList([
            TimestepEmbedSequential(*[_swap_resblock(l) for l in blk])
            for blk in self.input_blocks
        ])

        self.middle_block = TimestepEmbedSequential(
            *[_swap_resblock(l) for l in self.middle_block]
        )

        self.output_blocks = nn.ModuleList([
            TimestepEmbedSequential(*[_swap_resblock(l) for l in blk])
            for blk in self.output_blocks
        ])


class UNet_Mamba4_V2(UNetModel):
    """
    UNet with direct MambaVision layer integration.
    Uses MambaVision's hybrid Mamba-Transformer blocks.
    """
    def __init__(self, *args, mamba_d_state=16, mamba_expand=2,
                 use_transformer_in_bottleneck=True, **kwargs):
        super().__init__(*args, **kwargs)

        self.use_transformer_in_bottleneck = use_transformer_in_bottleneck

        def create_hybrid_block(layer, stage_idx):
            """Create a hybrid block based on stage."""
            if not isinstance(layer, ResBlock):
                return layer

            # Determine processing mode based on stage
            # Early stages (0,1): Use conv mode
            # Middle stages (2): Mix of Mamba and Transformer
            # Late stages (3+): Use transformer for fine details
            use_transformer = stage_idx >= len(self.channel_mult) - 1 and self.use_transformer_in_bottleneck
            depth = 2 if stage_idx < 2 else 3

            return MambaVisionResBlock2(
                layer.channels,
                layer.emb_channels,
                layer.dropout,
                out_channels=layer.out_channels,
                use_scale_shift_norm=layer.use_scale_shift_norm,
                dims=2,
                use_checkpoint=layer.use_checkpoint,
                up=layer.updown and isinstance(layer.h_upd, Upsample),
                down=layer.updown and isinstance(layer.h_upd, Downsample),
                depth=depth,
                window_size=8 if stage_idx < 2 else 14,  # Adaptive window size
                use_transformer=use_transformer,
                cconv=getattr(self, 'cconv', False)
            )

        # Track stage indices for encoder path
        stage_idx = 0
        new_input_blocks = []

        for i, blk in enumerate(self.input_blocks):
            new_layers = []
            for layer in blk:
                new_layers.append(create_hybrid_block(layer, stage_idx))
            new_input_blocks.append(TimestepEmbedSequential(*new_layers))

            # Increment stage at downsampling
            if any(isinstance(l, (Downsample, ResBlock)) and getattr(l, 'down', False) for l in blk):
                stage_idx += 1

        self.input_blocks = nn.ModuleList(new_input_blocks)

        # Middle block uses full processing
        self.middle_block = TimestepEmbedSequential(
            *[create_hybrid_block(l, len(self.channel_mult) - 1) for l in self.middle_block]
        )

        # Output blocks mirror input stages
        new_output_blocks = []
        for i, blk in enumerate(self.output_blocks):
            # Calculate reverse stage index
            stage_idx = len(self.channel_mult) - 1 - (i // (self.num_res_blocks + 1))
            stage_idx = max(0, stage_idx)  # Ensure non-negative

            new_layers = []
            for layer in blk:
                new_layers.append(create_hybrid_block(layer, stage_idx))
            new_output_blocks.append(TimestepEmbedSequential(*new_layers))

        self.output_blocks = nn.ModuleList(new_output_blocks)


class UNet_Mamba4_V3(UNetModel):
    """
    UNet with bidirectional Mamba and local-global fusion.
    """
    def __init__(self, *args, mamba_d_state=16, mamba_expand=2, **kwargs):
        super().__init__(*args, **kwargs)

        def _swap_resblock(layer):
            if isinstance(layer, ResBlock):
                return MambaResBlock_BiDirectional(
                    layer.channels,
                    layer.emb_channels,
                    layer.dropout,
                    out_channels=layer.out_channels,
                    use_conv=layer.use_conv,
                    use_scale_shift_norm=layer.use_scale_shift_norm,
                    dims=2,
                    use_checkpoint=layer.use_checkpoint,
                    up=layer.updown and isinstance(layer.h_upd, Upsample),
                    down=layer.updown and isinstance(layer.h_upd, Downsample),
                    mamba_d_state=mamba_d_state,
                    mamba_expand=mamba_expand,
                    cconv=getattr(self, 'cconv', False)
                )
            else:
                return layer

        # Apply replacements
        self.input_blocks = nn.ModuleList([
            TimestepEmbedSequential(*[_swap_resblock(l) for l in blk])
            for blk in self.input_blocks
        ])

        self.middle_block = TimestepEmbedSequential(
            *[_swap_resblock(l) for l in self.middle_block]
        )

        self.output_blocks = nn.ModuleList([
            TimestepEmbedSequential(*[_swap_resblock(l) for l in blk])
            for blk in self.output_blocks
        ])


class UNet_Mamba4_Hybrid(UNetModel):
    """
    Hybrid UNet-Mamba architecture combining all three approaches.

    Key features:
    1. Stage-aware processing (Approach 1): Conv-heavy early, Mamba-heavy late
    2. MambaVision layers (Approach 2): Hybrid Mamba-Transformer blocks
    3. Bidirectional + Local-Global (Approach 3): Better feature capture
    4. Positional embeddings throughout
    5. Adaptive architecture based on resolution
    """

    def __init__(self, *args,
                 mamba_d_state=16,
                 mamba_expand=2,
                 use_bidirectional=True,
                 use_transformer_in_bottleneck=True,
                 adaptive_fusion=True,
                 **kwargs):
        super().__init__(*args, **kwargs)

        self.use_bidirectional = use_bidirectional
        self.use_transformer_in_bottleneck = use_transformer_in_bottleneck
        self.adaptive_fusion = adaptive_fusion

        def create_hybrid_resblock(layer, stage_idx, block_idx):
            """Create a hybrid ResBlock based on stage and position."""
            if not isinstance(layer, ResBlock):
                return layer

            # Determine architecture based on stage
            if stage_idx < 2:
                # Early stages: Use stage-aware approach (mostly conv)
                return MambaVisionResBlock(
                    layer.channels,
                    layer.emb_channels,
                    layer.dropout,
                    out_channels=layer.out_channels,
                    use_conv=layer.use_conv,
                    use_scale_shift_norm=layer.use_scale_shift_norm,
                    dims=2,
                    use_checkpoint=layer.use_checkpoint,
                    up=layer.updown and isinstance(layer.h_upd, Upsample),
                    down=layer.updown and isinstance(layer.h_upd, Downsample),
                    stage_idx=stage_idx,
                    mamba_d_state=mamba_d_state,
                    mamba_expand=mamba_expand,
                    cconv=getattr(self, 'cconv', False)
                )
            elif stage_idx == len(self.channel_mult) - 1 and self.use_transformer_in_bottleneck:
                # Bottleneck: Use MambaVision layers with transformer
                return MambaVisionResBlock2(
                    layer.channels,
                    layer.emb_channels,
                    layer.dropout,
                    out_channels=layer.out_channels,
                    use_scale_shift_norm=layer.use_scale_shift_norm,
                    dims=2,
                    use_checkpoint=layer.use_checkpoint,
                    up=layer.updown and isinstance(layer.h_upd, Upsample),
                    down=layer.updown and isinstance(layer.h_upd, Downsample),
                    depth=3,
                    window_size=14,
                    use_transformer=True,
                    cconv=getattr(self, 'cconv', False)
                )
            else:
                # Middle stages: Use bidirectional with local-global fusion
                if self.use_bidirectional and self.adaptive_fusion:
                    return MambaResBlock_BiDirectional(
                        layer.channels,
                        layer.emb_channels,
                        layer.dropout,
                        out_channels=layer.out_channels,
                        use_conv=layer.use_conv,
                        use_scale_shift_norm=layer.use_scale_shift_norm,
                        dims=2,
                        use_checkpoint=layer.use_checkpoint,
                        up=layer.updown and isinstance(layer.h_upd, Upsample),
                        down=layer.updown and isinstance(layer.h_upd, Downsample),
                        mamba_d_state=mamba_d_state,
                        mamba_expand=mamba_expand,
                        cconv=getattr(self, 'cconv', False)
                    )
                else:
                    # Fallback to MambaVision approach
                    return MambaVisionResBlock2(
                        layer.channels,
                        layer.emb_channels,
                        layer.dropout,
                        out_channels=layer.out_channels,
                        use_scale_shift_norm=layer.use_scale_shift_norm,
                        dims=2,
                        use_checkpoint=layer.use_checkpoint,
                        up=layer.updown and isinstance(layer.h_upd, Upsample),
                        down=layer.updown and isinstance(layer.h_upd, Downsample),
                        depth=2,
                        window_size=8,
                        use_transformer=False,
                        cconv=getattr(self, 'cconv', False)
                    )

        # Process input blocks
        stage_idx = 0
        new_input_blocks = []

        for block_idx, blk in enumerate(self.input_blocks):
            new_layers = []
            for layer in blk:
                new_layers.append(create_hybrid_resblock(layer, stage_idx, block_idx))
            new_input_blocks.append(TimestepEmbedSequential(*new_layers))

            # Increment stage at downsampling
            if any(isinstance(l, (Downsample, ResBlock)) and getattr(l, 'down', False) for l in blk):
                stage_idx += 1

        self.input_blocks = nn.ModuleList(new_input_blocks)

        # Middle block uses bottleneck configuration
        middle_stage = len(self.channel_mult) - 1
        self.middle_block = TimestepEmbedSequential(
            *[create_hybrid_resblock(l, middle_stage, -1) for l in self.middle_block]
        )

        # Output blocks mirror input stages but in reverse
        new_output_blocks = []
        for block_idx, blk in enumerate(self.output_blocks):
            stage_idx = len(self.channel_mult) - 1 - (block_idx // (self.num_res_blocks + 1))
            stage_idx = max(0, stage_idx)

            new_layers = []
            for layer in blk:
                new_layers.append(create_hybrid_resblock(layer, stage_idx, block_idx))
            new_output_blocks.append(TimestepEmbedSequential(*new_layers))

        self.output_blocks = nn.ModuleList(new_output_blocks)


class EncoderUNetModel(nn.Module):
    """
    The half UNet model with attention and timestep embedding.
    For usage, see UNet.
    """

    def __init__(
            self,
            image_size,
            in_channels,
            model_channels,
            out_channels,
            num_res_blocks,
            attention_resolutions,
            dropout=0,
            channel_mult=(1, 2, 4, 8),
            conv_resample=True,
            dims=2,
            use_checkpoint=False,
            use_fp16=False,
            num_heads=1,
            num_head_channels=-1,
            num_heads_upsample=-1,
            use_scale_shift_norm=False,
            resblock_updown=False,
            use_new_attention_order=False,
            pool="adaptive",
            lib_name='ldm',
            *args,
            **kwargs
    ):
        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.cconv = lib_name == 'lidm'

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, padding=1, cconv=self.cconv)
                )
            ]
        )
        self._feature_size = model_channels
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=num_head_channels,
                use_new_attention_order=use_new_attention_order,
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self._feature_size += ch
        self.pool = pool
        if pool == "adaptive":
            self.out = nn.Sequential(
                normalization(ch),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                zero_module(conv_nd(dims, ch, out_channels, 1)),
                nn.Flatten(),
            )
        elif pool == "attention":
            assert num_head_channels != -1
            self.out = nn.Sequential(
                normalization(ch),
                nn.SiLU(),
                AttentionPool2d(
                    (image_size // ds), ch, num_head_channels, out_channels
                ),
            )
        elif pool == "spatial":
            self.out = nn.Sequential(
                nn.Linear(self._feature_size, 2048),
                nn.ReLU(),
                nn.Linear(2048, self.out_channels),
            )
        elif pool == "spatial_v2":
            self.out = nn.Sequential(
                nn.Linear(self._feature_size, 2048),
                normalization(2048),
                nn.SiLU(),
                nn.Linear(2048, self.out_channels),
            )
        else:
            raise NotImplementedError(f"Unexpected {pool} pooling")

    def convert_to_fp16(self):
        """
        Convert the torso of the model to float16.
        """
        self.input_blocks.apply(convert_module_to_f16)
        self.middle_block.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        """
        Convert the torso of the model to float32.
        """
        self.input_blocks.apply(convert_module_to_f32)
        self.middle_block.apply(convert_module_to_f32)

    def forward(self, x, timesteps):
        """
        Apply the model to an input batch.
        :param x: an [N x C x ...] Tensor of inputs.
        :param timesteps: a 1-D batch of timesteps.
        :return: an [N x K] Tensor of outputs.
        """
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        results = []
        h = x.type(self.dtype)
        for module in self.input_blocks:
            h = module(h, emb)
            if self.pool.startswith("spatial"):
                results.append(h.type(x.dtype).mean(dim=(2, 3)))
        h = self.middle_block(h, emb)
        if self.pool.startswith("spatial"):
            results.append(h.type(x.dtype).mean(dim=(2, 3)))
            h = th.cat(results, axis=-1)
            return self.out(h)
        else:
            h = h.type(x.dtype)
            return self.out(h)
