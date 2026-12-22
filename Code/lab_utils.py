import os
import re
import glob
import inspect
import sys
import random
from collections import Counter
from typing import List, Dict, Tuple, Optional, Callable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score


import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import unicodedata
import spacy
try:
    import emoji
except ImportError:
    emoji = None


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD_IDX, BOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3
_NLP = None



def print_lab_utils_guide(section: Optional[str] = None) -> None:
    """Print available helpers in lab_utils grouped by task (or filter by one section)."""
    groups = {
        "housekeeping": [
            "set_seed",
            "get_device"
        ],
        "data": [
            "load_emoji_splits",
            "make_concatenated_df",
            "build_vocab",
            "make_dataloaders",
            "split_emoji",
            "tokenize_english",
        ],
        "eval": [
            "fit_word_cooccurrence_baseline",
            "predict_word_cooccurrence",
            "fit_nn_embedding_baseline",
            "evaluate_predictions",
        ],
        "model": [
            "train_seq2seq_epoch",
            "eval_seq2seq_loss",
            "generate_predictions",
            "decode_ids_to_emojis",
        ],
        "plot": [
            "plot_data_overview",
            "plot_losses",
            "plot_precision_recall_by_emoji",
            "plot_attention_map",
        ],
    }

    mod = sys.modules[__name__]
    if section :
        selected = {section: groups[section]}
    
        for sec_name, fn_names in selected.items():
            print(f"\n=== {sec_name} ===")
            for fn_name in fn_names:
                obj = getattr(mod, fn_name, None)
                if not callable(obj):
                    continue
                sig = str(inspect.signature(obj))
                doc = inspect.getdoc(obj)
                summary = doc.splitlines()[0] if doc else ""
                print(f"  • {fn_name}")
                print(f"      ->{sig}")
                if summary:
                    print(f"      ->{summary}")
    else :
        print(f"\n=== available sections ===")
        for sec_name, fn_names in groups.items():
            print(f"\n=== {sec_name} ===")
            for fn_name in fn_names:
                print(f"  • {fn_name}")

def set_seed(seed: int = 42) -> None:
    "Set all seeds for random, numpy and torch"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    "Check on which device pytorch computations are be made. Defaults to cuda if gpu is available, cpu otherwise"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    return device


def split_emoji(text: str) -> List[str]:
    """Segment emojis while keeping ZWJ sequences and skin-tone modifiers intact."""
    if not isinstance(text, str) or not text:
        return []
    if emoji is not None and hasattr(emoji, "emoji_list"):
        items = emoji.emoji_list(text)
        if items:
            return [item["emoji"] for item in items]
    raise Exception("Library emoji not installed, use pip install emoji")


def _get_nlp():
  global _NLP
  if _NLP is None:
    # Disable unused components for faster tokenization; keep tagger/attribute_ruler if needed
    _NLP = spacy.load(
        "en_core_web_sm", disable=["parser", "ner", "lemmatizer"]
    )
  return _NLP


def tokenize_english(text: str) -> List[str]:
  if not isinstance(text, str) or not text.strip():
    return []
  doc = _get_nlp()(text)
  return [tok.text.lower() for tok in doc if not tok.is_space]


def _read_emoji_csv(path: str, stage: int) -> pd.DataFrame:
    """Read one stage CSV and normalise its columns to text / emoji / stage / emoji_tokens."""
    df = pd.read_csv(path)
    col_map = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in {"text", "sentence", "english", "input", "source"} and "text" not in col_map.values():
            col_map[c] = "text"
        elif cl in {"emoji", "emojis", "target", "output", "label"} and "emoji" not in col_map.values():
            col_map[c] = "emoji"
    df = df.rename(columns=col_map)
    if not {"text", "emoji"}.issubset(df.columns):
        raise ValueError(f"{path}: expected a text and an emoji column, found {list(df.columns)}")
    df = df[["text", "emoji"]].dropna().drop_duplicates().reset_index(drop=True)
    df["len_sequence_emoji"] = stage
    df["emoji_tokens"] = df["emoji"].apply(split_emoji)
    return df[df["emoji_tokens"].map(len) > 0].reset_index(drop=True)


def load_emoji_splits(
    data_dir: str = "./data",
    stages: Tuple[int, ...] = (4, 5, 6),
    val_ratio: float = 0.1,
    seed: int = 42,
    max_rows: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load emoji_dataset_stage_X.csv (train) and emoji_dataset_stage_X_eval.csv (test); hold out val from train."""
    pattern = re.compile(r"stage(\d+)(_eval)?\.csv$", re.IGNORECASE)
    train_frames, test_frames = [], []
    for path in sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)):
        m = pattern.search(os.path.basename(path))
        if m is None or int(m.group(1)) not in stages:
            continue
        stage = int(m.group(1))
        (test_frames if m.group(2) else train_frames).append(_read_emoji_csv(path, stage))

    if not train_frames or not test_frames:
        raise FileNotFoundError(
            f"Need emoji_dataset_stage_X.csv and emoji_dataset_stage_X_eval.csv for stages {stages} in {data_dir} "
            f"(found {len(train_frames)} train and {len(test_frames)} eval files)."
        )

    train_full = pd.concat(train_frames, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_df = pd.concat(test_frames, ignore_index=True)
    if max_rows is not None:
        train_full, test_df = train_full.iloc[:max_rows], test_df.iloc[:max_rows]

    n_val = int(len(train_full) * val_ratio)
    val_df = train_full.iloc[:n_val].reset_index(drop=True)
    train_df = train_full.iloc[n_val:].reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}  (stages {stages})")
    return train_df, val_df, test_df


def build_vocab(sequences: List[List[str]], min_freq: int = 1) -> Tuple[Dict[str, int], Dict[int, str]]:
    counts = Counter(tok for seq in sequences for tok in seq)
    itos = list(SPECIAL_TOKENS)
    for tok, freq in counts.most_common():
        if freq >= min_freq and tok not in itos:
            itos.append(tok)
    stoi = {tok: i for i, tok in enumerate(itos)}
    return stoi, {i: tok for i, tok in enumerate(itos)}


class EmojiSeqDataset(Dataset):
    def __init__(self, df: pd.DataFrame, src_stoi: Dict[str, int], tgt_stoi: Dict[str, int]):
        self.texts = df["text"].tolist()
        self.seqs = df["emoji_tokens"].tolist()
        self.src_stoi = src_stoi
        self.tgt_stoi = tgt_stoi

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        src_ids = [self.src_stoi.get(t, UNK_IDX) for t in tokenize_english(self.texts[idx])]
        tgt_ids = [BOS_IDX] + [self.tgt_stoi.get(t, UNK_IDX) for t in self.seqs[idx]] + [EOS_IDX]
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)


def make_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    src_stoi: Dict[str, int],
    tgt_stoi: Dict[str, int],
    batch_size: int = 32,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    def collate(batch):
        srcs, tgts = zip(*batch)
        lens = torch.tensor([len(s) for s in srcs], dtype=torch.long) #lengths of the sequences, for padding
        return (
            nn.utils.rnn.pad_sequence(srcs, batch_first=True, padding_value=PAD_IDX),
            lens,
            nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=PAD_IDX),
        )

    return (
        DataLoader(EmojiSeqDataset(train_df, src_stoi, tgt_stoi), batch_size=batch_size, shuffle=True, collate_fn=collate),
        DataLoader(EmojiSeqDataset(val_df, src_stoi, tgt_stoi), batch_size=batch_size, shuffle=False, collate_fn=collate),
        DataLoader(EmojiSeqDataset(test_df, src_stoi, tgt_stoi), batch_size=batch_size, shuffle=False, collate_fn=collate),
    )


# --- Metrics ---

def _ngrams(tokens: List[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_corpus_bleu(references: List[List[str]], hypotheses: List[List[str]], max_n: int = 4, smooth: float = 1e-9) -> float:
    precs = []
    for n in range(1, max_n + 1):
        matches = total = 0
        for ref, hyp in zip(references, hypotheses):
            r_ng, h_ng = _ngrams(ref, n), _ngrams(hyp, n)
            total += sum(h_ng.values())
            matches += sum(min(cnt, r_ng.get(ng, 0)) for ng, cnt in h_ng.items())
        precs.append((matches + smooth) / (total + smooth))
    ref_len = sum(len(r) for r in references)
    hyp_len = sum(len(h) for h in hypotheses)
    if hyp_len == 0:
        return 0.0
    bp = 1.0 if hyp_len > ref_len else float(np.exp(1.0 - ref_len / max(hyp_len, 1)))
    return float(bp * np.exp(sum(np.log(p) for p in precs) / max_n))


def compute_corpus_rouge_n(references: List[List[str]], hypotheses: List[List[str]], n: int = 1) -> float:
    overlap = total_ref = 0
    for ref, hyp in zip(references, hypotheses):
        r_ng, h_ng = _ngrams(ref, n), _ngrams(hyp, n)
        total_ref += sum(r_ng.values())
        overlap += sum(min(cnt, h_ng.get(ng, 0)) for ng, cnt in r_ng.items())
    return float(overlap / max(total_ref, 1))


def evaluate_predictions(references: List[List[str]], hypotheses: List[List[str]], name: str = "Model") -> Dict[str, float]:
    em = float(np.mean([r == h for r, h in zip(references, hypotheses)])) if references else 0.0
    b4 = compute_corpus_bleu(references, hypotheses, max_n=4)
    r1 = compute_corpus_rouge_n(references, hypotheses, n=1)
    r2 = compute_corpus_rouge_n(references, hypotheses, n=2)
    print(f"[{name:26s}] EM: {em:.4f} | BLEU-4: {b4:.4f} | ROUGE-1: {r1:.4f} | ROUGE-2: {r2:.4f}")
    return {"exact_match": em, "bleu_4": b4, "rouge_1": r1, "rouge_2": r2}

def show_sample_predictions(
    texts: List[str],
    gold_seqs: List[List[str]],
    preds_by_label: Dict[str, List[List[str]]],
    n: int = 4,
) -> None:
  for i in range(min(n, len(texts))):
    gold = gold_seqs[i]
    print(f"[{i}]")
    print(f"  text : {texts[i]}")
    print(f"  gold : {' '.join(gold)}")
    for label, pred_list in preds_by_label.items():
      pred = pred_list[i]
      pred_str = " ".join(pred) if isinstance(pred, list) else str(pred)
      print(f"  prediction -- {label}: {pred_str}")
    print("-" * 55)
    

# --- Training & Decoding Helpers ---

def train_seq2seq_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    teacher_forcing_ratio: float = 0.7,
    clip_grad: float = 1.0,
    use_amp: bool = True,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> float:
    model.train()
    total_loss = 0.0
    amp_on = use_amp and (device.type == "cuda")
    if scaler is None and amp_on:
        scaler = torch.amp.GradScaler("cuda")

    for src, src_lens, tgt in dataloader: #src sequence, src sequence lengths, target sequence
        src, src_lens, tgt = src.to(device), src_lens.to(device), tgt.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast(device_type=device.type, enabled=amp_on):
            out = model(src, src_lens, tgt, teacher_forcing_ratio=teacher_forcing_ratio)
            logits = out[0] if isinstance(out, tuple) else out
            targets = tgt[:, 1:].contiguous()
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

        if scaler is not None and amp_on:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()
        total_loss += loss.item()

    return total_loss / max(len(dataloader), 1)


@torch.no_grad()
def eval_seq2seq_loss(model: nn.Module, dataloader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    for src, src_lens, tgt in dataloader:
        src, src_lens, tgt = src.to(device), src_lens.to(device), tgt.to(device)
        out = model(src, src_lens, tgt, teacher_forcing_ratio=0.0)
        logits = out[0] if isinstance(out, tuple) else out
        targets = tgt[:, 1:].contiguous()
        total_loss += criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)).item()
    return total_loss / max(len(dataloader), 1)


def decode_ids_to_emojis(token_ids: List[int], tgt_itos: Dict[int, str]) -> List[str]:
    out = []
    for idx in token_ids:
        if idx == EOS_IDX:
            break
        if idx in (PAD_IDX, BOS_IDX, UNK_IDX):
            continue
        tok = tgt_itos.get(idx)
        if tok and tok not in SPECIAL_TOKENS:
            out.append(tok)
    return out

@torch.no_grad()
def greedy_decode_lstm(model: Seq2SeqLSTM, src: torch.Tensor, src_lens: torch.Tensor, max_len: int = 15):
    _, hidden = model.encoder(src, src_lens)
    inp = torch.full((src.size(0),), BOS_IDX, dtype=torch.long, device=src.device)
    decoded = []
    for _ in range(max_len):
        logits, hidden = model.decoder.forward_step(inp, hidden)
        next_tok = logits.argmax(dim=-1)
        tok_id = int(next_tok[0].item())
        if tok_id == EOS_IDX:
            break
        decoded.append(tok_id)
        inp = next_tok

    return decoded, None
    
@torch.no_grad()
def generate_predictions(
    model: nn.Module,
    df: pd.DataFrame,
    src_stoi: Dict[str, int],
    tgt_itos: Dict[int, str],
    device: torch.device,
    decode_fn: Callable = greedy_decode_lstm,
    max_len: int = 16,
) -> List[List[str]]:
    model.eval()
    preds = []
    for text in df["text"].tolist():
        src_ids = [src_stoi.get(t, UNK_IDX) for t in tokenize_english(text)]
        src_t = torch.tensor([src_ids], dtype=torch.long, device=device)
        lens_t = torch.tensor([len(src_ids)], dtype=torch.long, device=device)
        pred_ids, _ = decode_fn(model, src_t, lens_t, max_len=max_len)
        preds.append(decode_ids_to_emojis(pred_ids, tgt_itos))
    return preds


# --- Plots ---

def emoji_label(em: str) -> str:
  # Uses the first base character if a variation selector like U+FE0F is present
  base_char = em[0]
  try:
    return unicodedata.name(base_char).lower()
  except ValueError:
    return em
      
def plot_data_overview(df: pd.DataFrame, top_k: int = 15) -> None:
  src_lens = [len(tokenize_english(t)) for t in df["text"]]
  tgt_lens = [len(seq) for seq in df["emoji_tokens"]]
  counts = Counter(em for seq in df["emoji_tokens"] for em in seq)

  fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
  axes[0].hist(src_lens, bins=18, color="#4C72B0", edgecolor="white")
  axes[0].set_title("Input Length (tokens)")

  axes[1].hist(
      tgt_lens,
      bins=range(1, max(tgt_lens) + 2),
      color="#55A868",
      edgecolor="white",
      align="left",
  )
  axes[1].set_title("Target Emoji Count")

  top_items = counts.most_common(top_k)[::-1]
  labels = [emoji_label(k) for k, _ in top_items]
  values = [v for _, v in top_items]

  axes[2].barh(labels, values, color="#C44E52")
  axes[2].set_title(f"Top {top_k} Emojis")

  plt.tight_layout()
  plt.show()


def plot_losses(train_losses: List[float], val_losses: List[float], title: str = "Loss") -> None:
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(6.5, 3.6))
    plt.plot(epochs, train_losses, marker="o", label="Train")
    plt.plot(epochs, val_losses, marker="s", label="Val")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_precision_recall_by_emoji(
    references: List[List[str]],
    hypotheses: List[List[str]],
    top_k: int = 6,
) -> None:
  top_ems = [
      em
      for em, _ in Counter(em for seq in references for em in seq).most_common(
          top_k
      )
  ]
  plt.figure(figsize=(6.5, 4.2))
  for em in top_ems:
    y_true = [1 if em in r else 0 for r in references]
    y_score = [
        min(1.0, h.count(em) / max(r.count(em), 1)) if h.count(em) > 0 else 0.0
        for r, h in zip(references, hypotheses)
    ]
    if sum(y_true) == 0:
      continue
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    label_name = emoji_label(em)
    plt.plot(rec, prec, marker="o", label=f"{label_name} (AP={ap:.2f})")
  plt.title(f"Precision-Recall (Top {top_k} Emojis)")
  plt.xlabel("Recall")
  plt.ylabel("Precision")
  plt.xlim([-0.05, 1.05])
  plt.ylim([-0.05, 1.05])
  plt.legend(fontsize=8.5)
  plt.grid(True, alpha=0.3)
  plt.tight_layout()
  plt.show()


def plot_attention_map(
    attn_weights: np.ndarray,
    src_tokens: List[str],
    tgt_tokens: List[str],
    title: str = "Attention",
) -> None:
  tgt_labels = [emoji_label(tok) for tok in tgt_tokens]
  fig, ax = plt.subplots(
      figsize=(
          max(5.5, len(src_tokens) * 0.65),
          max(3.5, len(tgt_labels) * 0.45),
      )
  )
  im = ax.imshow(
      attn_weights,
      cmap="viridis",
      aspect="auto",
      vmin=0.0,
      vmax=max(attn_weights.max(), 1e-6),
  )
  ax.set_xticks(range(len(src_tokens)))
  ax.set_yticks(range(len(tgt_labels)))
  ax.set_xticklabels(src_tokens, rotation=45, ha="right")
  ax.set_yticklabels(tgt_labels)
  ax.set_xlabel("Input Tokens")
  ax.set_ylabel("Generated Emojis")
  ax.set_title(title)
  plt.colorbar(im, ax=ax)
  plt.tight_layout()
  plt.show()