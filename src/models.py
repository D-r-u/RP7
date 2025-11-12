import torch
import torch.nn as nn
import torchvision.models as models

def get_backbone(name='mobilenet_v2', pretrained=True, embed_dim=512):
    """
    Returns (model, feat_dim)
    model(x) -> embedding tensor (batch, feat_dim)
    """
    if name == 'resnet18':
        net = models.resnet18(pretrained=pretrained)
        feat_dim = net.fc.in_features
        # remove fc and adaptive pool -> create embedding head
        modules = list(net.children())[:-1]  # remove fc
        feature_extractor = nn.Sequential(*modules)  # ends with avgpool
        model = nn.Sequential(feature_extractor, nn.Flatten(), nn.Linear(feat_dim, embed_dim))
        return model, embed_dim

    if name == 'vgg16':
        net = models.vgg16(pretrained=pretrained)
        feat_dim = net.classifier[0].in_features
        # replace classifier with embedding head
        features = net.features
        model = nn.Sequential(
            features,
            nn.AdaptiveAvgPool2d((7,7)),
            nn.Flatten(),
            nn.Linear(feat_dim, embed_dim)
        )
        return model, embed_dim

    if name == 'mobilenet_v2':
        net = models.mobilenet_v2(pretrained=pretrained)
        feat_dim = net.classifier[1].in_features
        # keep features, replace classifier with embedding head
        features = net.features
        model = nn.Sequential(
            features,
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten(),
            nn.Linear(feat_dim, embed_dim)
        )
        return model, embed_dim

    raise ValueError('Unknown backbone')

def set_finetune_mode(model: nn.Module, mode='none'):
    """
    mode: 'none' (freeze all), 'last' (train last linear layer only), 'all' (train all)
    """
    if mode == 'none':
        for p in model.parameters():
            p.requires_grad = False
    elif mode == 'last':
        for p in model.parameters():
            p.requires_grad = False
        # assume last module is Linear
        last = list(model.modules())[-1]
        if isinstance(last, nn.Linear):
            for p in last.parameters():
                p.requires_grad = True
        else:
            # fallback: unfreeze final linear layers
            for m in reversed(list(model.modules())):
                if isinstance(m, nn.Linear):
                    for p in m.parameters():
                        p.requires_grad = True
                    break
    elif mode == 'all':
        for p in model.parameters():
            p.requires_grad = True
    else:
        raise ValueError('mode unknown')
