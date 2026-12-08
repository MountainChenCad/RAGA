"""B1 methods: Image ProtoNet, SimpleShot, MatchingNet (all eval-only)."""
import torch
from common import l2n, cosine_scores


def proto_predict(support_z, support_y, query_z, episode_classes):
    protos = []
    for c in episode_classes:
        zc = support_z[support_y == c]
        protos.append(zc.mean(0))
    protos = l2n(torch.stack(protos, 0))
    scores = cosine_scores(query_z, protos)
    pred_local = scores.argmax(1)
    pred_global = torch.tensor(
        [episode_classes[i] for i in pred_local.tolist()],
        device=query_z.device, dtype=torch.long,
    )
    return pred_global, scores, protos


def simpleshot_predict(support_z, support_y, query_z, episode_classes, train_mean=None):
    if train_mean is not None:
        support_z = support_z - train_mean.to(support_z.device)
        query_z = query_z - train_mean.to(query_z.device)
    support_z = l2n(support_z)
    query_z = l2n(query_z)
    protos = []
    for c in episode_classes:
        protos.append(support_z[support_y == c].mean(0))
    protos = l2n(torch.stack(protos, 0))
    scores = cosine_scores(query_z, protos)
    pred_local = scores.argmax(1)
    pred_global = torch.tensor(
        [episode_classes[i] for i in pred_local.tolist()],
        device=query_z.device, dtype=torch.long,
    )
    return pred_global, scores


def matchingnet_predict(support_z, support_y, query_z, episode_classes, tau=0.07):
    support_z = l2n(support_z)
    query_z = l2n(query_z)
    sim = torch.matmul(query_z, support_z.T) / tau
    attn = torch.softmax(sim, dim=1)
    probs = []
    for c in episode_classes:
        mask = (support_y == c).float()
        probs.append(torch.matmul(attn, mask))
    probs = torch.stack(probs, dim=1)
    pred_local = probs.argmax(1)
    pred_global = torch.tensor(
        [episode_classes[i] for i in pred_local.tolist()],
        device=query_z.device, dtype=torch.long,
    )
    return pred_global, probs
