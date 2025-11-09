import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import List, Tuple
import torch.nn.functional as F
from datasets import load_from_disk
import nltk
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm
import sentencepiece as spm
import pickle

nltk.download('punkt')

# ------------------ Transformer 基础模块 ------------------

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :].to(x.dtype)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, value)
        return out, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn = ScaledDotProductAttention(dropout)

    def forward(self, query, key, value, mask=None):
        bsz = query.size(0)
        def split(x):
            x = x.view(bsz, -1, self.n_heads, self.d_k).transpose(1, 2)
            return x
        Q = split(self.w_q(query))
        K = split(self.w_k(key))
        V = split(self.w_v(value))
        if mask is not None:
            mask = mask.unsqueeze(1) if mask.dim() == 3 else mask
        out, _ = self.attn(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(bsz, -1, self.d_model)
        return self.w_o(out)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        attn = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + self.drop(attn))
        ff = self.ff(x)
        x = self.norm2(x + self.drop(ff))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask=None, tgt_mask=None):
        attn1 = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.drop(attn1))
        attn2 = self.cross_attn(x, enc_out, enc_out, src_mask)
        x = self.norm2(x + self.drop(attn2))
        ff = self.ff(x)
        x = self.norm3(x + self.drop(ff))
        return x


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, max_len, dropout=0.1, use_pos_encoding=True):
        super().__init__()
        self.use_pos_encoding = use_pos_encoding
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, max_len) if use_pos_encoding else None
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        x = self.embedding(x) * math.sqrt(self.d_model)
        if self.use_pos_encoding:
            x = self.pos(x)
        x = self.drop(x)
        for l in self.layers:
            x = l(x, src_mask)
        return x


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, max_len, dropout=0.1, use_pos_encoding=True):
        super().__init__()
        self.use_pos_encoding = use_pos_encoding
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, max_len) if use_pos_encoding else None
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        x = self.embedding(x) * math.sqrt(self.d_model)
        if self.use_pos_encoding:
            x = self.pos(x)
        x = self.drop(x)
        for l in self.layers:
            x = l(x, enc_output, src_mask, tgt_mask)
        return x


class SimpleTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, n_layers, n_heads, d_ff, max_len, dropout=0.1, use_pos_encoding=True):
        super().__init__()
        self.encoder = Encoder(src_vocab_size, d_model, n_layers, n_heads, d_ff, max_len, dropout, use_pos_encoding)
        self.decoder = Decoder(tgt_vocab_size, d_model, n_layers, n_heads, d_ff, max_len, dropout, use_pos_encoding)
        self.out = nn.Linear(d_model, tgt_vocab_size)

    def forward(self, src, tgt_input, src_mask=None, tgt_mask=None):
        enc = self.encoder(src, src_mask)
        dec = self.decoder(tgt_input, enc, src_mask, tgt_mask)
        return self.out(dec)


# ------------------ 数据处理 & BPE ------------------

def load_iwslt_en_de(local_path="/opt/data/private/lionel/transformer/data/iwslt2017-en-de"):
    data = {'train': [], 'validation': [], 'test': []}
    dataset_dict = load_from_disk(local_path)
    for split in ['train', 'validation', 'test']:
        if split not in dataset_dict:
            continue
        ds = dataset_dict[split]
        pairs = []
        print(f"🔄 Loading {split} split...")
        for ex in tqdm(ds, desc=f"Processing {split}", ncols=100):
            if 'translation' in ex:
                en = ex['translation'].get('en', '')
                de = ex['translation'].get('de', '')
            else:
                en = ex.get('en', '')
                de = ex.get('de', '')
            if en and de:
                pairs.append((en, de))
        data[split] = pairs
    return data


def prepare_pairs_bpe(pairs, sp_src, sp_tgt, eos_idx):
    ids = []
    for s, t in pairs:
        s_ids = sp_src.encode(s)
        t_ids = sp_tgt.encode(t) + [eos_idx]
        ids.append((s_ids, t_ids))
    return ids


def collate_fn(batch, pad_idx, sos_idx):
    srcs, tgts = zip(*batch)
    max_src, max_tgt = max(len(s) for s in srcs), max(len(t) for t in tgts)
    src_batch, tgt_in, tgt_out = [], [], []
    for s, t in zip(srcs, tgts):
        src_batch.append(s + [pad_idx]*(max_src-len(s)))
        tgt_in.append([sos_idx]+t[:-1]+[pad_idx]*(max_tgt-len(t)))
        tgt_out.append(t+[pad_idx]*(max_tgt-len(t)))
    return torch.tensor(src_batch), torch.tensor(tgt_in), torch.tensor(tgt_out)


def create_masks(src, tgt_input, pad_idx):
    src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)
    tgt_pad_mask = (tgt_input != pad_idx).unsqueeze(1).unsqueeze(2)
    T = tgt_input.size(1)
    subsequent_mask = torch.tril(torch.ones((T, T), device=src.device)).bool()
    tgt_mask = tgt_pad_mask & subsequent_mask.unsqueeze(0)
    return src_mask, tgt_mask


# ------------------ 训练 & BLEU ------------------

def train_epoch(model, dataloader, optimizer, criterion, pad_idx, device, clip=None):
    model.train()
    total_loss = 0.0
    loop = tqdm(dataloader, desc="Training", ncols=100, leave=False)
    for src, tgt_in, tgt_out in loop:
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
        src_mask, tgt_mask = create_masks(src, tgt_in, pad_idx)
        optimizer.zero_grad()
        logits = model(src, tgt_in, src_mask, tgt_mask)
        loss = criterion(logits.view(-1, logits.size(-1)), tgt_out.view(-1))
        loss.backward()
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item()
        loop.set_postfix(loss=total_loss / (loop.n + 1))
    return total_loss / len(dataloader)


def evaluate_bleu_and_samples(model, dataloader, pad_idx, sp_src, sp_tgt, sos_idx, eos_idx, max_len=50, n_samples=3, beam_size=3):
    """
    Beam search 解码
    """
    model.eval()
    references, hypotheses = [], []
    samples = []
    device = next(model.parameters()).device

    with torch.no_grad():
        for src, tgt_in, tgt_out in dataloader:
            src, tgt_out = src.to(device), tgt_out.to(device)
            bsz = src.size(0)
            src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)

            # 每个样本初始化 beam
            beam_seqs = torch.full((bsz, beam_size, 1), sos_idx, dtype=torch.long, device=device)
            beam_scores = torch.zeros(bsz, beam_size, device=device)

            for t in range(max_len):
                all_candidates = []

                for i in range(beam_size):
                    outputs = beam_seqs[:, i, :]
                    tgt_mask = (outputs != pad_idx).unsqueeze(1).unsqueeze(2)
                    T = outputs.size(1)
                    subsequent_mask = torch.tril(torch.ones((T, T), device=device)).bool()
                    tgt_mask = tgt_mask & subsequent_mask.unsqueeze(0)
                    logits = model(src, outputs, src_mask, tgt_mask)
                    log_probs = torch.log_softmax(logits[:, -1, :], dim=-1)  # bsz x vocab_size

                    # 更新 beam_scores
                    scores = beam_scores[:, i].unsqueeze(1) + log_probs  # bsz x vocab_size
                    all_candidates.append(scores)

                # 合并所有 beam 的候选
                all_scores = torch.cat(all_candidates, dim=1)  # bsz x (beam_size*vocab)
                top_scores, top_idx = torch.topk(all_scores, beam_size, dim=1)  # 每个样本选 top beam_size

                new_beams = []
                new_beam_scores = []
                vocab_size = log_probs.size(1)
                for b in range(bsz):
                    beams = []
                    scores = []
                    for j in range(beam_size):
                        beam_id = top_idx[b, j] // vocab_size
                        token_id = top_idx[b, j] % vocab_size
                        new_seq = torch.cat([beam_seqs[b, beam_id, :], token_id.view(1)], dim=0)
                        beams.append(new_seq)
                        scores.append(top_scores[b, j])
                    new_beams.append(torch.stack(beams))
                    new_beam_scores.append(torch.tensor(scores, device=device))
                beam_seqs = torch.stack(new_beams)
                beam_scores = torch.stack(new_beam_scores)

            # 取每个样本分数最高的 beam
            best_seqs = beam_seqs[:, 0, 1:]  # 去掉 sos

            for i in range(bsz):
                ref = sp_tgt.decode([t.item() for t in tgt_out[i] if t.item() != pad_idx])
                hyp = sp_tgt.decode([t.item() for t in best_seqs[i] if t.item() != pad_idx and t.item() != eos_idx])
                references.append([ref.split()])
                hypotheses.append(hyp.split())
                if len(samples) < n_samples:
                    src_text = sp_src.decode([t.item() for t in src[i] if t.item() != pad_idx])
                    samples.append((src_text, hyp, ref))

    bleu = corpus_bleu(references, hypotheses)
    return bleu, samples

def evaluate_loss(model, dataloader, criterion, pad_idx, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for src, tgt_in, tgt_out in dataloader:
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            src_mask, tgt_mask = create_masks(src, tgt_in, pad_idx)
            logits = model(src, tgt_in, src_mask, tgt_mask)
            loss = criterion(logits.view(-1, logits.size(-1)), tgt_out.view(-1))
            total_loss += loss.item()
    return total_loss / len(dataloader)

# ------------------ 主训练流程 ------------------

def main_iwslt(train_subset=None, epochs=5, lr=3e-4, configs=None):
    global device
    data = load_iwslt_en_de()
    train_pairs = data['train']
    if train_subset is not None and train_subset > 0:
        train_pairs = train_pairs[:train_subset]
        print(f"Using subset of training data: {len(train_pairs)} samples.")
    else:
        print(f"Using full training data: {len(train_pairs)} samples.")
    val_pairs = data['validation']

    # ---------- BPE 模型加载 ----------
    bpe_dir = "/opt/data/private/lionel/transformer/data/bpe"
    sp_src = spm.SentencePieceProcessor()
    sp_src.load(os.path.join(bpe_dir, "sp_en.model"))
    sp_tgt = spm.SentencePieceProcessor()
    sp_tgt.load(os.path.join(bpe_dir, "sp_de.model"))

    pad_idx = sp_tgt.piece_to_id("<pad>")
    unk_idx = sp_tgt.piece_to_id("<unk>")
    sos_idx = sp_tgt.piece_to_id("<sos>")
    eos_idx = sp_tgt.piece_to_id("<eos>")

    # ---------- 准备数据 ----------
    train_data = prepare_pairs_bpe(train_pairs, sp_src, sp_tgt, eos_idx)
    val_data = prepare_pairs_bpe(val_pairs, sp_src, sp_tgt, eos_idx)

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True,
                              collate_fn=lambda x: collate_fn(x, pad_idx, sos_idx))
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False,
                            collate_fn=lambda x: collate_fn(x, pad_idx, sos_idx))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    os.makedirs("results", exist_ok=True)

    for cfg in configs:
        print(f"\n🚀 Training config: n_heads={cfg['n_heads']}, n_layers={cfg['n_layers']}, PosEnc={cfg['use_pos']}")
        model = SimpleTransformer(len(sp_src), len(sp_tgt), 256, cfg['n_layers'], cfg['n_heads'], 1024, 1024, 0.1, cfg['use_pos']).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

        # ---------- 取消 checkpoint 加载，每次从零训练 ----------
        start_epoch = 0
        train_losses, val_losses, val_bleus = [], [], []

        # ---------- 训练循环 ----------
        for ep in range(start_epoch, epochs):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, pad_idx, device)
            val_loss = evaluate_loss(model, val_loader, criterion, pad_idx, device)
            bleu, samples = evaluate_bleu_and_samples(model, val_loader, pad_idx, sp_src, sp_tgt, sos_idx, eos_idx)

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            val_bleus.append(bleu)

            print(f"Epoch {ep+1}/{epochs} | Train Loss={train_loss:.3f} | Val Loss={val_loss:.3f} | Val BLEU={bleu*100:.2f}")

            # ---------- 保存 checkpoint（可选） ----------
            checkpoint_path = f"results/checkpoint_heads{cfg['n_heads']}_layers{cfg['n_layers']}_pos{cfg['use_pos']}.pth"
            torch.save({
                'epoch': ep,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_losses': train_losses,
                'val_losses': val_losses,
                'val_bleus': val_bleus
            }, checkpoint_path)

        # 打印样例翻译
        print("\n🌍 Qualitative Samples:")
        for src, hyp, ref in samples:
            print(f"[SRC] {src}\n[PRED] {hyp}\n[REF] {ref}\n")

        # 保存最终模型
        model_path = f"results/model_heads{cfg['n_heads']}_layers{cfg['n_layers']}_pos{cfg['use_pos']}.pth"
        torch.save(model.state_dict(), model_path)
        print(f"✅ Model saved to {model_path}")

        # 保存指标数据
        metrics_path = f"results/metrics_heads{cfg['n_heads']}_layers{cfg['n_layers']}_pos{cfg['use_pos']}.pkl"
        with open(metrics_path, "wb") as f:
            import pickle
            pickle.dump({
                'train_losses': train_losses,
                'val_losses': val_losses,
                'val_bleus': val_bleus
            }, f)


if __name__ == "__main__":
    configs = [
        {'n_heads': 8, 'n_layers': 4, 'use_pos': True},
        {'n_heads': 4, 'n_layers': 4, 'use_pos': True},
        {'n_heads': 2, 'n_layers': 4, 'use_pos': True},
        {'n_heads': 8, 'n_layers': 4, 'use_pos': False},  # 消融实验：去掉位置编码
    ]
    main_iwslt(train_subset=None, epochs=10, configs=configs)