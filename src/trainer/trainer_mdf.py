import os
import logging
import torch
import torch.nn as nn
import wandb
import numpy as np
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score


# =========================================================
# Helper functions
# =========================================================
def hard_bce(logits, label):
    return nn.functional.binary_cross_entropy_with_logits(logits, label)

def make_soft_target(label, certainty_eff):
    """
    certainty_eff:
      1 -> delta = 0.30
      2 -> delta = 0.15
      3 -> delta = 0.05

    For sarcasm (y=1):
      y_soft = 1 - delta
    For non-sarcasm (y=0):
      y_soft = delta
      Since non-sarcasm is forced to certainty=3, that becomes 0.05
    """
    delta = torch.zeros_like(label, dtype=torch.float32)
    delta[certainty_eff == 1] = 0.30
    delta[certainty_eff == 2] = 0.15
    delta[certainty_eff == 3] = 0.05
    y_soft = torch.where(label > 0.5, 1.0 - delta, delta)
    return y_soft

"""
def make_certainty_weight(certainty_eff):

    
    w = torch.ones_like(certainty_eff, dtype=torch.float32)
    w[certainty_eff == 1] = 1.0
    w[certainty_eff == 2] = 1.5
    w[certainty_eff == 3] = 2.0
    return w / w.mean().clamp_min(1e-6)
"""
def make_certainty_weight(certainty_eff):
    """
    Soft-label only setting:
    all samples have equal weight.
    """
    return torch.ones_like(certainty_eff, dtype=torch.float32)

def certainty_aware_bce(logits, label, certainty_eff):
    """
    BCE with certainty-aware soft targets and certainty-based sample weights.
    """
    y_soft = make_soft_target(label, certainty_eff)
    w = make_certainty_weight(certainty_eff)

    prob = torch.sigmoid(logits)
    prob = prob.clamp(1e-6, 1.0 - 1e-6)

    per_sample = -(
        y_soft * torch.log(prob) +
        (1.0 - y_soft) * torch.log(1.0 - prob)
    )
    return (w * per_sample).mean()


def gate_supervision_loss(alpha, cue_target, label, certainty_eff):
    """
    Gate supervision on sarcastic rows only.

    alpha:      [B, 3]  softmax gate output
    cue_target: [B, 3]  soft target distribution from dataset
    """
    sarcastic_mask = (label > 0.5)

    if sarcastic_mask.sum() == 0:
        return torch.tensor(0.0, device=alpha.device)

    alpha_s = alpha[sarcastic_mask]
    cue_s = cue_target[sarcastic_mask]
    cert_s = certainty_eff[sarcastic_mask]

    per_sample = -(cue_s * torch.log(alpha_s.clamp_min(1e-8))).sum(dim=-1)
    w = make_certainty_weight(cert_s)
    return (w * per_sample).mean()


def brier_score(prob, label):
    return ((prob - label) ** 2).mean().item()


def ece_score(prob, label, n_bins=15):
    prob = prob.detach().cpu().numpy()
    label = label.detach().cpu().numpy().astype(int)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = len(prob)

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i < n_bins - 1:
            mask = (prob >= lo) & (prob < hi)
        else:
            mask = (prob >= lo) & (prob <= hi)

        if mask.sum() == 0:
            continue

        conf = prob[mask].mean()
        acc = ((prob[mask] >= 0.5).astype(int) == label[mask]).mean()
        ece += (mask.sum() / N) * abs(acc - conf)

    return float(ece)


def gate_alignment_ce(alpha, cue_target, label):
    """
    Cross-entropy alignment between alpha and cue_target,
    computed on sarcastic rows only.
    """
    sarcastic_mask = (label > 0.5)
    if sarcastic_mask.sum() == 0:
        return None

    alpha_s = alpha[sarcastic_mask]
    cue_s = cue_target[sarcastic_mask]

    ce = -(cue_s * torch.log(alpha_s.clamp_min(1e-8))).sum(dim=-1)
    return ce.mean().item()


def pair_overlap_acc(alpha, cue_target, label):
    """
    Evaluate only pair-labeled sarcastic rows.

    Pair targets:
      [0.5,0.5,0]
      [0.5,0,0.5]
      [0,0.5,0.5]
    """
    sarcastic_mask = (label > 0.5)
    if sarcastic_mask.sum() == 0:
        return None

    alpha_s = alpha[sarcastic_mask]
    cue_s = cue_target[sarcastic_mask]

    top2 = torch.topk(alpha_s, k=2, dim=-1).indices
    scores = []

    for i in range(alpha_s.size(0)):
        q = cue_s[i].tolist()
        if q in ([0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]):
            pred_set = set(top2[i].tolist())
            target_set = set([j for j, val in enumerate(q) if val > 0.0])
            scores.append(1.0 if pred_set == target_set else 0.0)

    if len(scores) == 0:
        return None
    return float(sum(scores) / len(scores))


def risk_coverage(prob, label, n_points=10):
    """
    Confidence = |p - 0.5|
    Risk = error rate on the kept subset
    """
    prob = prob.detach().cpu()
    label = label.detach().cpu()

    confidence = (prob - 0.5).abs()
    order = torch.argsort(confidence, descending=True)

    prob = prob[order]
    label = label[order]

    N = len(prob)
    out = []

    for frac in np.linspace(0.1, 1.0, n_points):
        k = max(1, int(N * frac))
        pred = (prob[:k] >= 0.5).long().numpy()
        gold = label[:k].long().numpy()
        risk = 1.0 - accuracy_score(gold, pred)
        out.append((float(frac), float(risk)))

    return out


# =========================================================
# Trainer
# =========================================================

class MTLTrainer:
    print("DEBUG: trainer_mdf loaded")
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        optimizer,
        config,
        device
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.config = config
        self.device = device

        # Reuse lambda_gate as gate supervision weight for minimal changes
        self.lambda_gate = config.get('lambda_gate', 0.3)

        self.epochs = config.get('epochs', 50)
        self.clip_grad = config.get('clip_grad', 1.0)

        self.save_dir = config.get('save_dir', 'output')
        os.makedirs(self.save_dir, exist_ok=True)

        total_steps = len(self.train_loader) * self.epochs
        warmup_steps = int(total_steps * config.get('warmup_ratio', 0.1))
        self.scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        self.patience = config.get('patience', 5)
        self.best_val_f1 = 0.0
        self.early_step = 0

        if config.get('use_wandb', True):
            wandb.init(
                project=config.get('wandb_project', 'MTL_Sarcasm_Detection'),
                config=config,
                name=config.get('run_name', 'baseline_run')
            )
            wandb.watch(self.model, log="all", log_freq=100)

    def train_epoch(self, epoch):
        self.model.train()
        total_loss, total_cls_loss, total_gate_loss = 0, 0, 0

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.epochs} [Train]")

        for batch in progress_bar:
            features = {
                'text': batch['text'].to(self.device),
                'audio': batch['audio'].to(self.device),
                'video': batch['video'].to(self.device)
            }

            if self.config.get('ablate_text', False):
                features['text'] = torch.zeros_like(features['text'])
            if self.config.get('ablate_audio', False):
                features['audio'] = torch.zeros_like(features['audio'])
            if self.config.get('ablate_video', False):
                features['video'] = torch.zeros_like(features['video'])

            labels = batch['label'].to(self.device).float()

            # Compatible with your current dataset if it still uses "certainty"
            if 'certainty_eff' in batch:
                certainty_eff = batch['certainty_eff'].to(self.device).long()
            else:
                certainty_eff = batch['certainty'].to(self.device).long()

            cue_target = batch['cue_target'].to(self.device).float()

            self.optimizer.zero_grad()

            outputs = self.model(features)
            cls_logits = outputs["cls_logits"].squeeze()
            alpha = outputs["alpha"]

            if self.config.get("use_certainty", False):
                loss_cls = certainty_aware_bce(cls_logits, labels, certainty_eff)
            else:
                loss_cls = hard_bce(cls_logits, labels)
            loss_gate = gate_supervision_loss(alpha, cue_target, labels, certainty_eff)
            loss = loss_cls + (self.lambda_gate * loss_gate)

            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            total_cls_loss += loss_cls.item()
            total_gate_loss += loss_gate.item()

            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'gate_l': f"{loss_gate.item():.4f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.2e}"
            })

            if wandb.run is not None:
                wandb.log({
                    "train/batch_loss": loss.item(),
                    "train/batch_cls_loss": loss_cls.item(),
                    "train/batch_gate_loss": loss_gate.item(),
                    "train/lr": self.scheduler.get_last_lr()[0]
                })

        avg_loss = total_loss / len(self.train_loader)
        return avg_loss

    @torch.no_grad()
    def eval_epoch(self, epoch):
        self.model.eval()
        total_loss, total_cls_loss, total_gate_loss = 0, 0, 0

        all_labels, all_probs = [], []
        all_cue_targets, all_alpha = [], []
        all_certainty_eff = []

        progress_bar = tqdm(self.val_loader, desc=f"Epoch {epoch}/{self.epochs} [Val]")

        for batch in progress_bar:
            features = {
                'text': batch['text'].to(self.device),
                'audio': batch['audio'].to(self.device),
                'video': batch['video'].to(self.device)
            }

            if self.config.get('ablate_text', False):
                features['text'] = torch.zeros_like(features['text'])
            if self.config.get('ablate_audio', False):
                features['audio'] = torch.zeros_like(features['audio'])
            if self.config.get('ablate_video', False):
                features['video'] = torch.zeros_like(features['video'])

            labels = batch['label'].to(self.device).float()

            if 'certainty_eff' in batch:
                certainty_eff = batch['certainty_eff'].to(self.device).long()
            else:
                certainty_eff = batch['certainty'].to(self.device).long()

            cue_target = batch['cue_target'].to(self.device).float()

            outputs = self.model(features)
            cls_logits = outputs["cls_logits"].squeeze()
            alpha = outputs["alpha"]

            if self.config.get("use_certainty", False):
                loss_cls = certainty_aware_bce(cls_logits, labels, certainty_eff)
            else:
                loss_cls = hard_bce(cls_logits, labels)
            loss_gate = gate_supervision_loss(alpha, cue_target, labels, certainty_eff)
            loss = loss_cls + (self.lambda_gate * loss_gate)

            total_loss += loss.item()
            total_cls_loss += loss_cls.item()
            total_gate_loss += loss_gate.item()

            probs = torch.sigmoid(cls_logits)

            all_labels.append(labels.cpu())
            all_probs.append(probs.cpu())
            all_cue_targets.append(cue_target.cpu())
            all_alpha.append(alpha.cpu())
            all_certainty_eff.append(certainty_eff.cpu())

        labels = torch.cat(all_labels)
        probs = torch.cat(all_probs)
        cue_target = torch.cat(all_cue_targets)
        alpha = torch.cat(all_alpha)
        certainty_eff = torch.cat(all_certainty_eff)

        preds = (probs > 0.5).int()

        acc = accuracy_score(labels.numpy(), preds.numpy())
        f1 = f1_score(labels.numpy(), preds.numpy(), average='macro')
        brier = brier_score(probs, labels)
        ece = ece_score(probs, labels, n_bins=15)
        gate_ce = gate_alignment_ce(alpha, cue_target, labels)
        pair_acc = pair_overlap_acc(alpha, cue_target, labels)
        rc = risk_coverage(probs, labels, n_points=10)

        avg_loss = total_loss / len(self.val_loader)

        metrics = {
            "val/loss": avg_loss,
            "val/cls_loss": total_cls_loss / len(self.val_loader),
            "val/gate_loss": total_gate_loss / len(self.val_loader),
            "val/acc": acc,
            "val/macro_f1": f1,
            "val/brier": brier,
            "val/ece": ece,
        }

        if gate_ce is not None:
            metrics["val/gate_ce"] = gate_ce
        if pair_acc is not None:
            metrics["val/pair_acc"] = pair_acc

        # Log a simple summary from risk-coverage
        if len(rc) > 0:
            metrics["val/risk_at_50cov"] = min(rc, key=lambda x: abs(x[0] - 0.5))[1]

        if wandb.run is not None:
            wandb.log(metrics)

        logging.info(
            f"\nVal Epoch {epoch}: "
            f"Loss={avg_loss:.4f}, "
            f"ACC={acc:.4f}, "
            f"F1={f1:.4f}, "
            f"Brier={brier:.4f}, "
            f"ECE={ece:.4f}, "
            f"GateCE={gate_ce if gate_ce is not None else 'NA'}\n"
        )

        return avg_loss, f1

    def train(self):
        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_loss, val_f1 = self.eval_epoch(epoch)

            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.early_step = 0

                save_path = os.path.join(self.save_dir, "best_model.pth")
                torch.save(self.model.state_dict(), save_path)
                logging.info(f"🔥 Best model saved at epoch {epoch} with Val F1: {val_f1:.4f}")
            else:
                self.early_step += 1
                logging.info(f"⚠️ Early stopping counter: {self.early_step} out of {self.patience}")

            if self.early_step >= self.patience:
                logging.info("🛑 Early stopping triggered. Training stopped.")
                break

        if wandb.run is not None:
            wandb.finish()