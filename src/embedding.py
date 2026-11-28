from __future__ import annotations
from itertools import chain
from pathlib import Path
from typing import Optional
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn as nn
import numpy as np

MODEL_NAME = "zhihan1996/DNABERT-2-117M"
EMBED_DIM = 768
def load_dnabert2(
    model_name: str = MODEL_NAME,
    device: Optional[str] = None,
    trust_remote_code: bool = True,
):
    """Load the DNABERT-2 tokenizer and encoder once for repeated inference."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )
    model = model.to(device)
    model.eval()
    return tokenizer, model, torch.device(device)


def finetune_dnabert2(
    sequences,
    labels,
    tokenizer,
    model,
    device,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
    val_frac: float = 0.1,
    seed: int = 0,
    out_dir: Optional[str] = None,
):
    """Minimal DNABERT-2 fine-tuning on the ACR classification task.

    A linear head is attached to the [CLS] embedding and trained together
    with the encoder using binary cross-entropy; the checkpoint with the
    best validation loss is kept.  Returns (tokenizer, model, device) with
    the fine-tuned weights loaded, so downstream embedding generation is a
    drop-in replacement for the pre-trained model.
    """
    n = len(sequences)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = max(1, int(n * val_frac))
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    model.train()
    head = nn.Linear(EMBED_DIM, 1).to(device)
    opt = torch.optim.AdamW(chain(model.parameters(), head.parameters()), lr=lr)
    crit = nn.BCEWithLogitsLoss()

    def forward_logits(batch_seqs):
        enc = tokenizer(
            batch_seqs, return_tensors="pt", padding=True,
            truncation=True, max_length=512,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        hidden = model(**enc)[0][:, 0]  # [CLS] token embedding
        return head(hidden).squeeze(1)

    best_val = float("inf")
    best_state = None
    best_head = None
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(train_idx)
        for s in range(0, len(order), batch_size):
            pick = order[s:s + batch_size]
            batch = [sequences[int(i)] for i in pick]
            y = torch.tensor(
                [labels[int(i)] for i in pick],
                dtype=torch.float32, device=device)
            loss = crit(forward_logits(batch), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        val_losses = []
        with torch.no_grad():
            for s in range(0, len(val_idx), batch_size):
                pick = val_idx[s:s + batch_size]
                batch = [sequences[int(i)] for i in pick]
                y = torch.tensor(
                    [labels[int(i)] for i in pick],
                    dtype=torch.float32, device=device)
                val_losses.append(crit(forward_logits(batch), y).item())
        val_loss = float(np.mean(val_losses))
        print(f"DNABERT-2 fine-tune epoch {epoch}/{epochs}: val BCE = {val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            best_head = {k: v.detach().cpu().clone()
                         for k, v in head.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        torch.save(best_head, out_dir / "finetune_head.pt")
        print(f"Saved fine-tuned DNABERT-2 to {out_dir}")
    del head
    return tokenizer, model, device


def token_to_base_projection(
    sequence: str,
    token_embeddings: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    """Project token-level embeddings back to nucleotide coordinates.

    Parameters
    ----------
    sequence:
        Input nucleotide sequence.
    token_embeddings:
        Array of shape (n_tokens, 768), including any special tokens.
    offsets:
        Array of shape (n_tokens, 2) returned by the tokenizer.

    Returns
    -------
    np.ndarray
        Array of shape (len(sequence), 768), where each nucleotide position
        contains the mean of all token embeddings whose offset covers that
        nucleotide position.
    """
    sequence = sequence.upper()
    seq_len = len(sequence)

    if token_embeddings.ndim != 2 or token_embeddings.shape[1] != EMBED_DIM:
        raise ValueError(
            f"Expected token embeddings with shape (n_tokens, {EMBED_DIM}), "
            f"got {token_embeddings.shape}"
        )
    if offsets.ndim != 2 or offsets.shape[1] != 2:
        raise ValueError(f"Expected offsets with shape (n_tokens, 2), got {offsets.shape}")
    if len(offsets) != len(token_embeddings):
        raise ValueError("Number of offsets and token embeddings must match")

    bp_sum = np.zeros((seq_len, EMBED_DIM), dtype=np.float32)
    bp_count = np.zeros(seq_len, dtype=np.int32)

    for i, (start, end) in enumerate(offsets.tolist()):
        start, end = int(start), int(end)
        # CLS/SEP and other special tokens normally have start == end == 0.
        if start == end:
            continue
        if start < 0 or end > seq_len or start >= end:
            raise ValueError(f"Invalid token offset ({start}, {end}) for sequence length {seq_len}")
        bp_sum[start:end] += token_embeddings[i].astype(np.float32, copy=False)
        bp_count[start:end] += 1

    uncovered = np.flatnonzero(bp_count == 0)
    if uncovered.size:
        raise ValueError(
            "Token-to-base projection left uncovered nucleotide positions; "
            f"first positions: {uncovered[:10].tolist()}"
        )

    return bp_sum / bp_count[:, None].astype(np.float32)


def generate_base_embedding(
    sequence: str,
    tokenizer,
    model,
    device: torch.device,
    max_length: int = 512,
) -> np.ndarray:
    """Generate a 768-d representation aligned to every nucleotide."""
    sequence = sequence.upper()
    if not sequence:
        raise ValueError("Empty sequence")

    encoding = tokenizer(
        sequence,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
        padding=False,
    )

    offsets = encoding.pop("offset_mapping")[0].cpu().numpy()

    # A 500-bp input should be fully represented.  Do not silently truncate or
    # pad here; silent shape changes would invalidate nucleotide-level analysis.
    max_end = int(offsets[:, 1].max()) if offsets.size else 0
    if max_end != len(sequence):
        raise ValueError(
            f"Tokenizer output does not fully cover the sequence: max offset {max_end}, "
            f"sequence length {len(sequence)}. Increase max_length or inspect tokenization."
        )

    model_inputs = {k: v.to(device) for k, v in encoding.items()}
    with torch.no_grad():
        outputs = model(**model_inputs)

    token_embeddings = outputs[0][0].detach().cpu().numpy()
    base_embedding = token_to_base_projection(sequence, token_embeddings, offsets)

    if base_embedding.shape != (len(sequence), EMBED_DIM):
        raise RuntimeError(
            f"Unexpected base embedding shape {base_embedding.shape}; "
            f"expected {(len(sequence), EMBED_DIM)}"
        )
    return base_embedding


def save_embedding(path: str | Path, embedding: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, embedding.astype(np.float32, copy=False))


if __name__ == "__main__":
    # Small standalone smoke test.  The main preprocessing workflow imports
    # generate_base_embedding() from this module.
    import argparse

    parser = argparse.ArgumentParser(description="Generate a DNABERT-2 base-aligned embedding")
    parser.add_argument("sequence", help="DNA sequence (e.g. ACGT...)")
    parser.add_argument("--out", default="bp_embedding.npy")
    args = parser.parse_args()

    tok, mdl, dev = load_dnabert2()
    emb = generate_base_embedding(args.sequence, tok, mdl, dev)
    save_embedding(args.out, emb)
    print(f"Saved {emb.shape} embedding to {args.out}")
