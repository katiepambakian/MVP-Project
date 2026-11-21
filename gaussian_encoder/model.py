
import copy

import torch
import torch.nn as nn


def expand_conv(old_conv, extra_channels=1):
    """
    Expand the input channels of a Conv1d or Conv3d layer.

    Preserve pretrained weights for the original channels.
    Initialise new channel weights to zero.
    """

    new_conv = type(old_conv)(
        in_channels=old_conv.in_channels + extra_channels,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=old_conv.bias is not None,
        padding_mode=old_conv.padding_mode,
    ).to(
        device=old_conv.weight.device,
        dtype=old_conv.weight.dtype,
    )

    # preserve pretrained weights
    with torch.no_grad():
        new_conv.weight.zero_()

        # Retain the pretrained XYZ weights
        new_conv.weight[:, :old_conv.in_channels].copy_(
            old_conv.weight
        )

        if old_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)

    return new_conv


class GaussianEncoder(nn.Module):
    """
    Gaussian-aware version of the SuperFlex point encoder.

    Inputs:
        coords:  (B, N, 3)
        opacity: (B, N, 1)

    Output:
        features: (B, N, 128)
    """

    def __init__(self, pretrained_encoder):
        super().__init__()

        # Copy rather than modify the original encoder
        self.encoder = copy.deepcopy(pretrained_encoder)

        # First PVConv processes the input features
        first_pvconv = self.encoder.stacked_pvconv[0]

        # Expand voxel feature processing: 3 -> 4
        first_pvconv.voxel_layers[0] = expand_conv(
            first_pvconv.voxel_layers[0]
        )

        # Expand point feature processing: 3 -> 4
        first_pvconv.point_features.layers[0] = expand_conv(
            first_pvconv.point_features.layers[0]
        )

    def forward(self, coords, opacity):
        # XYZ + opacity: (B, N, 4)
        features = torch.cat(
            [coords, opacity], dim=-1
        )

        # PVConv expects (B, channels, N)
        features = features.transpose(1, 2)
        xyz = coords.transpose(1, 2)

        # Keep XYZ as the spatial coordinates
        output, _ = self.encoder.stacked_pvconv(
            (features, xyz)
        )

        return output.transpose(1, 2)
