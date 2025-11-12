import torch
import torch.nn.functional as F

def compute_prototypes(embeddings, labels, num_classes):
    """
    embeddings: (N_support, D)
    labels: (N_support,) ints 0..C-1
    returns: (C, D) prototypes (mean embedding)
    """
    D = embeddings.size(1)
    prototypes = torch.zeros((num_classes, D), device=embeddings.device)
    for c in range(num_classes):
        mask = labels == c
        if mask.sum() == 0:
            prototypes[c] = 0
        else:
            prototypes[c] = embeddings[mask].mean(dim=0)
    return prototypes

def euclidean_dist(a, b):
    # a: N x D, b: M x D -> N x M distances
    n = a.size(0)
    m = b.size(0)
    a = a.unsqueeze(1).expand(n, m, -1)
    b = b.unsqueeze(0).expand(n, m, -1)
    return torch.sqrt(((a - b) ** 2).sum(dim=2) + 1e-8)

def prototypical_loss(prototypes, query_embeddings, query_labels):
    """
    prototypes: C x D
    query_embeddings: Q x D
    query_labels: Q
    """
    dists = euclidean_dist(query_embeddings, prototypes)  # Q x C
    # convert to log-probs
    log_p_y = F.log_softmax(-dists, dim=1)
    loss = F.nll_loss(log_p_y, query_labels)
    _, y_hat = log_p_y.max(1)
    acc = (y_hat == query_labels).float().mean().item()
    return loss, acc
