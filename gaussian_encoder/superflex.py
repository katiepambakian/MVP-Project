
import copy

import torch
import torch.nn as nn

# use our encoder
from gaussian_encoder.model import GaussianEncoder


class GaussianSuperFlex(nn.Module):
    def __init__(self, pretrained_model):
        super().__init__()

        # Make an independent copy of the full pretrained model
        self.model = copy.deepcopy(pretrained_model)

        # Replace its point encoder with our Gaussian-aware encoder
        self.model.point_encoder = GaussianEncoder(
            self.model.point_encoder
        )

    def forward(self, coords, opacity):
        # the only change is this encoder part

        # Our modified encoder accepts XYZ + opacity
        point_features = self.model.point_encoder(
            coords, opacity
        )

        # Original SuperFlex transformer decoder
        refined_queries_list, assign_matrices = self.model.layers(
            self.model.init_queries,
            point_features
        )

        outdict_list = []

        # Original SuperFlex primitive prediction logic
        for i, q in enumerate(refined_queries_list):
            outdict_list.append(
                self.model.heads(q[:, :-1, ...])
            )

            assign_matrix = torch.softmax(
                assign_matrices[i], dim=2
            )

            outdict_list[i]["assign_matrix"] = assign_matrix

        return outdict_list[-1]
