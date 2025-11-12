import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from models import get_backbone, set_finetune_mode
from prototypical import compute_prototypes, prototypical_loss
from datasets import GAFImageDataset, build_support_query
import argparse
from utils import set_seed

set_seed(42)


import sys
from tqdm import tqdm

def train_episode(model, device, support_imgs, support_labels,
                  finetune_mode='none', epochs=100, lr=1e-4):
    """
    Fine-tunes the backbone using the few-shot support set.
    Clean single-line progress bar for Windows terminals.
    """
    model.to(device)
    set_finetune_mode(model, finetune_mode)
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        print("[!] No trainable parameters. Skipping fine-tune.")
        return model

    optimizer = optim.Adam(params, lr=lr)
    dataset = torch.utils.data.TensorDataset(support_imgs, support_labels)
    loader = DataLoader(dataset, batch_size=max(4, len(support_imgs)), shuffle=True)

    print(f"[+] Fine-tuning backbone ({finetune_mode}) for {epochs} epochs on {len(support_imgs)} samples...")

    # Disable tqdm's multiline updates
    progress = tqdm(range(epochs), ncols=90, bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt}', leave=False, file=sys.stdout)

    for epoch in progress:
        model.train()
        total_loss = 0.0

        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            emb = model(xb)
            prototypes = compute_prototypes(emb.detach(), yb, num_classes=len(yb.unique()))
            loss = ((emb - prototypes[yb]) ** 2).sum(dim=1).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Compute small eval step periodically
        if (epoch + 1) % max(1, epochs // 10) == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                emb_s = model(support_imgs.to(device))
                protos = compute_prototypes(emb_s, support_labels.to(device),
                                            num_classes=len(support_labels.unique()))
                loss_eval, acc_eval = prototypical_loss(
                    protos, emb_s, support_labels.to(device)
                )
            # update tqdm line manually
            progress.set_description(f"[Fine-tuning {epoch+1}/{epochs}] "
                                     f"TrainLoss: {total_loss:.4f} | EvalLoss: {loss_eval:.4f} | Acc: {acc_eval*100:.2f}%")
            progress.refresh()

    print("\n[✓] Fine-tuning complete.")
    return model


def evaluate(model, device, support_imgs, support_labels, query_imgs, query_labels, num_classes):
    model.to(device)
    model.eval()
    with torch.no_grad():
        emb_support = model(support_imgs.to(device))
        prototypes = compute_prototypes(emb_support, support_labels.to(device), num_classes=num_classes)
        emb_query = model(query_imgs.to(device))
        loss, acc = prototypical_loss(prototypes, emb_query, query_labels.to(device))
    return loss.item(), acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='../data/gaf')
    parser.add_argument('--backbone', default='mobilenet_v2')
    parser.add_argument('--K', type=int, default=5)
    parser.add_argument('--M', type=int, default=15)
    parser.add_argument('--finetune', choices=['none', 'last', 'all'], default='last')
    parser.add_argument('--epochs_ft', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    dataset = GAFImageDataset(args.data)
    classes = sorted(dataset.class_to_idx.values())
    num_classes = len(classes)

    # Build support/query sets
    support_imgs, support_labels, query_imgs, query_labels = build_support_query(
        dataset, K=args.K, M=args.M, classes=classes
    )

    # Initialize model
    model, feat_dim = get_backbone(args.backbone, pretrained=True, embed_dim=512)

    # Fine-tune model
    model = train_episode(model, args.device, support_imgs, support_labels,
                          finetune_mode=args.finetune, epochs=args.epochs_ft, lr=args.lr)

    # Final evaluation
    loss, acc = evaluate(model, args.device, support_imgs, support_labels,
                         query_imgs, query_labels, num_classes=num_classes)
    print(f"\n[Final Evaluation] Loss: {loss:.4f} | Accuracy: {acc*100:.2f}%")


if __name__ == '__main__':
    main()
