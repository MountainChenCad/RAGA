"""Forward tests for the main RAGA-PB models."""

import os
import sys

import torch
from torch_geometric.data import Data

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.raga.gine_encoder import GINEEncoder
from models.raga.proto_head import ProtoClassifier
from models.raga.raga_pb import CrossModalPrototypeTranslator


def make_graph():
    x = torch.randn(4, 7)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    edge_attr = torch.randn(4, 8)
    graph = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    graph.global_node_idx = torch.tensor(0)
    return graph


def test_gine_encoder_forward():
    model = GINEEncoder()
    embedding, nodes = model(make_graph())
    assert embedding.shape == (1, 128)
    assert nodes.shape == (4, 128)


def test_prototype_classifier_forward():
    model = ProtoClassifier()
    support = torch.randn(10, 128)
    labels = torch.arange(5).repeat_interleave(2)
    query = torch.randn(15, 128)
    logits, prototypes = model(support, labels, 5, query)
    assert logits.shape == (15, 5)
    assert prototypes.shape == (5, 128)


def test_resmlp_transport_forward():
    model = CrossModalPrototypeTranslator()
    prototypes = torch.randn(6, 128)
    transported = model(prototypes)
    assert transported.shape == prototypes.shape
    torch.testing.assert_close(
        transported.norm(dim=-1), torch.ones(6), rtol=1e-5, atol=1e-6
    )
