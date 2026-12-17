# Copyright 2021 AlQuraishi Laboratory
# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Torsion angle head adapted from OpenFold StructureModule (Algorithm 20)."""

import torch
import torch.nn as nn

from duetrna.models.ipa_pytorch import Linear


class AngleResnetBlock(nn.Module):
    def __init__(self, c_hidden: int):
        super().__init__()
        self.c_hidden = c_hidden
        self.linear_1 = Linear(self.c_hidden, self.c_hidden, init="relu")
        self.linear_2 = Linear(self.c_hidden, self.c_hidden, init="final")
        self.relu = nn.ReLU()

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        s_initial = a
        a = self.relu(a)
        a = self.linear_1(a)
        a = self.relu(a)
        a = self.linear_2(a)
        return a + s_initial


class TorsionAngleHead(nn.Module):
    """Predict normalized [sin, cos] torsion pairs from single representations."""

    def __init__(self, c_in: int, c_hidden: int, no_blocks: int, no_angles: int, epsilon: float):
        super().__init__()
        self.c_in = c_in
        self.c_hidden = c_hidden
        self.no_blocks = no_blocks
        self.no_angles = no_angles
        self.eps = epsilon

        self.linear_in = Linear(self.c_in, self.c_hidden)
        self.linear_initial = Linear(self.c_in, self.c_hidden)
        self.layers = nn.ModuleList(
            AngleResnetBlock(c_hidden=self.c_hidden) for _ in range(self.no_blocks)
        )
        self.linear_out = Linear(self.c_hidden, self.no_angles * 2)
        self.relu = nn.ReLU()

    def forward(self, s: torch.Tensor, s_initial: torch.Tensor) -> torch.Tensor:
        s_initial = self.linear_initial(self.relu(s_initial))
        s = self.linear_in(self.relu(s)) + s_initial
        for layer in self.layers:
            s = layer(s)
        s = self.linear_out(self.relu(s))
        s = s.view(s.shape[:-1] + (-1, 2))
        norm_denom = torch.sqrt(
            torch.clamp(torch.sum(s ** 2, dim=-1, keepdim=True), min=self.eps)
        )
        return s / norm_denom
