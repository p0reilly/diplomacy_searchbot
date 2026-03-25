# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# Training-only code (Dataset class, encode_game, etc.) has been removed.
# This file retains only inference utilities imported by action_generation.py
# and multiproc_search_agent.py.

from typing import List

import torch

from fairdiplomacy.data.data_fields import DataFields
from fairdiplomacy.models.consts import MAX_SEQ_LEN
from fairdiplomacy.models.diplomacy_model.order_vocabulary import EOS_IDX
from fairdiplomacy.utils.cat_pad_sequences import cat_pad_sequences


# imported by RL code / multiproc_search_agent
def cat_pad_inputs(xs: List[DataFields]) -> DataFields:
    batch = DataFields({k: [x[k] for x in xs] for k in xs[0].keys()})
    for k, v in batch.items():
        if k == "x_possible_actions":
            batch[k] = cat_pad_sequences(v, pad_value=-1, pad_to_len=MAX_SEQ_LEN)
        elif k == "x_loc_idxs":
            batch[k] = cat_pad_sequences(v, pad_value=EOS_IDX, pad_to_len=MAX_SEQ_LEN)
        else:
            batch[k] = torch.cat(v)

    return batch


def shuffle_locations(batch: DataFields) -> DataFields:
    """Change location order in the batch randomly."""
    x_loc_idxs = batch["x_loc_idxs"]
    *batch_dims, _ = x_loc_idxs.shape
    device = x_loc_idxs.device

    loc_priority = torch.rand((*batch_dims, MAX_SEQ_LEN), device=device)
    # Shape: [batch_dims, 1]. Note, this will return 0 in case of adjustment
    # phase. That's a safe bet as we don't know how many actions will actually
    # present in y_actions.
    num_locs = (x_loc_idxs >= 0).sum(-1, keepdim=True)
    unsqueeze_shape = [1] * len(batch_dims) + [-1]
    invalid_mask = (
        torch.arange(MAX_SEQ_LEN, device=device).view(unsqueeze_shape).expand_as(loc_priority)
        >= num_locs
    )
    loc_priority += (1000 + torch.arange(MAX_SEQ_LEN, device=device)) * invalid_mask.float()
    perm = loc_priority.sort(dim=-1).indices
    return reorder_locations(batch, perm)


def reorder_locations(batch: DataFields, perm: torch.Tensor) -> DataFields:
    """Change location order in the batch according to the permutation."""
    batch = batch.copy()
    if "y_actions" in batch:
        y_actions = batch["y_actions"]
        batch["y_actions"] = y_actions.gather(-1, perm[..., : y_actions.shape[-1]])
        assert (
            (y_actions == -1) == (batch["y_actions"] == -1)
        ).all(), "permutation must keep undefined locations in place"

    if len(batch["x_possible_actions"].shape) == 3:
        batch["x_possible_actions"] = batch["x_possible_actions"].gather(
            -2, perm.unsqueeze(-1).repeat(1, 1, 469)
        )
    else:
        assert len(batch["x_possible_actions"].shape) == 4
        batch["x_possible_actions"] = batch["x_possible_actions"].gather(
            -2, perm.unsqueeze(-1).repeat(1, 1, 1, 469)
        )

    # In case if a move phase, x_loc_idxs is B x 81 or B x 7 x 81, where the
    # value in each loc is which order in the sequence it is (or -1 if not in
    # the sequence).
    new_x_loc_idxs = batch["x_loc_idxs"].clone()
    for lidx in range(perm.shape[-1]):
        mask = batch["x_loc_idxs"] == perm[..., lidx].unsqueeze(-1)
        new_x_loc_idxs[mask] = lidx
    batch["x_loc_idxs"] = new_x_loc_idxs
    return batch
