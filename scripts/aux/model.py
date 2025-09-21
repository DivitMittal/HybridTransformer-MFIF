import torch
import torch.nn as nn


class FocalModulation(nn.Module):
    def __init__(
        self,
        dim,
        focal_window=9,
        focal_level=2,
        use_postln=False,
        normalize_modulator=False,
    ):
        super().__init__()
        self.dim = dim
        self.focal_window = focal_window
        self.focal_level = focal_level
        self.use_postln = use_postln
        self.normalize_modulator = normalize_modulator

        self.f = nn.Linear(dim, 2 * dim + (self.focal_level + 1), bias=True)
        self.h = nn.Conv2d(dim, dim, kernel_size=1, stride=1, groups=1, bias=True)

        self.act = nn.GELU()
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.1)
        self.focal_layers = nn.ModuleList()

        self.kernel_sizes = []
        for k in range(self.focal_level):
            kernel_size = self.focal_window + 2 * k * 2
            self.focal_layers.append(
                nn.Sequential(
                    nn.Conv2d(
                        dim,
                        dim,
                        kernel_size=kernel_size,
                        stride=1,
                        groups=dim,
                        padding=kernel_size // 2,
                        bias=False,
                    ),
                    nn.GELU(),
                )
            )
            self.kernel_sizes.append(kernel_size)

        if self.use_postln:
            self.ln = nn.LayerNorm(dim)

    def forward(self, x):
        C = x.shape[-1]
        x = self.f(x)
        q, ctx, self.gates = torch.split(x, (C, C, self.focal_level + 1), -1)

        ctx = ctx.permute(0, 3, 1, 2).contiguous()
        ctx_all = 0
        for l in range(self.focal_level):
            ctx = self.focal_layers[l](ctx)
            ctx_all = (
                ctx_all
                + ctx * self.gates[:, :, :, l : l + 1].permute(0, 3, 1, 2).contiguous()
            )

        ctx_global = self.act(ctx.mean(2, keepdim=True).mean(3, keepdim=True))
        ctx_all = (
            ctx_all
            + ctx_global
            * self.gates[:, :, :, self.focal_level :].permute(0, 3, 1, 2).contiguous()
        )

        if self.normalize_modulator:
            ctx_all = ctx_all / (self.focal_level + 1)

        ctx_all = self.h(ctx_all).permute(0, 2, 3, 1).contiguous()
        x_out = q * ctx_all
        x_out = self.proj(x_out)
        x_out = self.proj_drop(x_out)

        if self.use_postln:
            x_out = self.ln(x_out)
        return x_out


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.1, proj_drop=0.1):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x_near, x_far):
        B, N, C = x_near.shape

        q_near = (
            self.wq(x_near)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        k_far = (
            self.wk(x_far)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        v_far = (
            self.wv(x_far)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )

        attn = (q_near @ k_far.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v_far).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossViTBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, drop=0.1):
        super().__init__()
        self.norm1_near = nn.LayerNorm(dim)
        self.norm1_far = nn.LayerNorm(dim)
        self.cross_attn = CrossAttention(dim, num_heads, attn_drop=drop, proj_drop=drop)

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x_near, x_far):
        cross_out = self.cross_attn(self.norm1_near(x_near), self.norm1_far(x_far))
        x_fused = x_near + cross_out
        x_fused = x_fused + self.mlp(self.norm2(x_fused))
        return x_fused


class FocalTransformerBlock(nn.Module):
    def __init__(self, dim, focal_window=9, focal_level=2, mlp_ratio=4.0, drop=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.focal_mod = FocalModulation(dim, focal_window, focal_level)

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        H, W = x.shape[1], x.shape[2]
        x = x.flatten(1, 2)
        x = x + self.focal_mod(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x.view(-1, H, W, x.shape[-1])


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size**2

        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x


class FocalCrossViTHybrid(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth_cross=4,
        depth_focal=6,
        num_heads=12,
        focal_window=9,
        focal_level=3,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        # Separate patch embedding layers for near and far focus images
        self.patch_embed_near = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.patch_embed_far = PatchEmbed(img_size, patch_size, in_chans, embed_dim)

        # Keep the original patch_embed for backward compatibility
        self.patch_embed = self.patch_embed_near

        num_patches = self.patch_embed_near.num_patches
        self.grid_size = int(num_patches**0.5)

        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.grid_size, self.grid_size, embed_dim)
        )

        self.cross_blocks = nn.ModuleList(
            [CrossViTBlock(embed_dim, num_heads) for _ in range(depth_cross)]
        )

        self.focal_blocks = nn.ModuleList(
            [
                FocalTransformerBlock(embed_dim, focal_window, focal_level)
                for _ in range(depth_focal)
            ]
        )

        self.fusion_norm = nn.LayerNorm(embed_dim)

        # Fixed decoder to handle correct input dimensions
        # Input will be (B, embed_dim, grid_size, grid_size) = (B, 768, 14, 14)
        # Need to upsample from 14x14 to 224x224 (16x upsampling)
        self.decoder = nn.Sequential(
            # 14x14 -> 28x28
            nn.ConvTranspose2d(embed_dim, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            # 28x28 -> 56x56
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # 56x56 -> 112x112
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # 112x112 -> 224x224
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # Final output layer
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

        self._init_weights()
    super().__init__()
    self.img_size = img_size
    self.patch_size = patch_size
    self.embed_dim = embed_dim

    # Separate patch embedding layers for near and far focus images
    self.patch_embed_near = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
    self.patch_embed_far = PatchEmbed(img_size, patch_size, in_chans, embed_dim)

    # Keep the original patch_embed for backward compatibility
    self.patch_embed = self.patch_embed_near

    num_patches = self.patch_embed_near.num_patches
    self.grid_size = int(num_patches**0.5)

    self.pos_embed = nn.Parameter(
        torch.zeros(1, self.grid_size, self.grid_size, embed_dim)
    )

    self.cross_blocks = nn.ModuleList(
        [CrossViTBlock(embed_dim, num_heads) for _ in range(depth_cross)]
    )

    self.focal_blocks = nn.ModuleList(
        [
            FocalTransformerBlock(embed_dim, focal_window, focal_level)
            for _ in range(depth_focal)
        ]
    )

    self.fusion_norm = nn.LayerNorm(embed_dim)

    self.decoder = nn.Sequential(
        nn.ConvTranspose2d(embed_dim, 512, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(512),
        nn.ReLU(inplace=True),
        nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),
        nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 3, kernel_size=3, padding=1),
        nn.Sigmoid(),
    )

    self._init_weights()

    def _init_weights(self):
        torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights_module)

    def _init_weights_module(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, near_focus, far_focus):
        B = near_focus.shape[0]
        device = near_focus.device  # Get device from input tensors

        # Ensure positional embeddings are on the same device as inputs
        pos_embed = self.pos_embed.to(device)

        # Use separate patch embedding layers for each input
        x_near = self.patch_embed_near(near_focus)
        x_far = self.patch_embed_far(far_focus)

        x_near = x_near + pos_embed
        x_far = x_far + pos_embed

        x_near_flat = x_near.flatten(1, 2)
        x_far_flat = x_far.flatten(1, 2)

        for cross_block in self.cross_blocks:
            x_fused_flat = cross_block(x_near_flat, x_far_flat)
            x_near_flat = 0.5 * x_near_flat + 0.5 * x_fused_flat
            x_far_flat = 0.5 * x_far_flat + 0.5 * cross_block(x_far_flat, x_near_flat)

        x_fused = (x_near_flat + x_far_flat) / 2
        x_fused = x_fused.view(B, self.grid_size, self.grid_size, self.embed_dim)

        for focal_block in self.focal_blocks:
            x_fused = focal_block(x_fused)

        x_fused = self.fusion_norm(x_fused)

        x_fused = x_fused.permute(0, 3, 1, 2)

        fused_image = self.decoder(x_fused)

        return fused_image
    B = near_focus.shape[0]

    # Use separate patch embedding layers for each input
    x_near = self.patch_embed_near(near_focus)
    x_far = self.patch_embed_far(far_focus)

    x_near = x_near + self.pos_embed
    x_far = x_far + self.pos_embed

    x_near_flat = x_near.flatten(1, 2)
    x_far_flat = x_far.flatten(1, 2)

    for cross_block in self.cross_blocks:
        x_fused_flat = cross_block(x_near_flat, x_far_flat)
        x_near_flat = 0.5 * x_near_flat + 0.5 * x_fused_flat
        x_far_flat = 0.5 * x_far_flat + 0.5 * cross_block(x_far_flat, x_near_flat)

    x_fused = (x_near_flat + x_far_flat) / 2
    x_fused = x_fused.view(B, self.grid_size, self.grid_size, self.embed_dim)

    for focal_block in self.focal_blocks:
        x_fused = focal_block(x_fused)

    x_fused = self.fusion_norm(x_fused)

    x_fused = x_fused.permute(0, 3, 1, 2)

    fused_image = self.decoder(x_fused)

    return fused_image


def create_model(img_size=224, **kwargs):
    model = FocalCrossViTHybrid(img_size=img_size, **kwargs)
    return model
