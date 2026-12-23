import gc
import math
import os
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download, snapshot_download
from peft import PeftModel
from tokenizers import Tokenizer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MAX_LEN_BPE = 48
MAX_LEN_MBART = 128
MBART_BASE = "facebook/mbart-large-50"
CODES = {"en": "en_XX", "ar": "ar_AR"}


def block_repeated_ngrams(logits, generated, n=2):
    if n < 2 or len(generated) < n - 1:
        return logits
    prefix = tuple(generated[-(n - 1):])
    for i in range(len(generated) - n + 1):
        if tuple(generated[i : i + n - 1]) == prefix:
            logits[generated[i + n - 1]] = -1e9
    return logits


def apply_repetition_penalty(logits, generated, penalty=1.2):
    if penalty == 1.0 or not generated:
        return logits
    for tok in set(generated):
        logits[tok] = logits[tok] / penalty if logits[tok] > 0 else logits[tok] * penalty
    return logits


def sample_next_token(logits, pad_id, sos_id, temperature=0.7, top_p=0.9, repetition_penalty=1.2, generated=None, no_repeat_ngram=2):
    logits = logits.clone()
    logits[pad_id] = -1e9
    logits[sos_id] = -1e9
    if generated is not None:
        logits = apply_repetition_penalty(logits, generated, repetition_penalty)
        logits = block_repeated_ngrams(logits, generated, no_repeat_ngram)
    probs = torch.softmax(logits / max(temperature, 1e-5), dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    mask = torch.cumsum(sorted_probs, dim=-1) - sorted_probs > top_p
    sorted_probs[mask] = 0.0
    sorted_probs /= sorted_probs.sum()
    return sorted_idx[torch.multinomial(sorted_probs, 1)].item()


def encode_source(bpe, text, sos_id, eos_id, max_len=MAX_LEN_BPE):
    return [sos_id] + bpe.encode(text).ids[: max_len - 2] + [eos_id]


def decode_bpe(bpe, ids, pad_id, sos_id, eos_id):
    clean = []
    for i in ids:
        if i == eos_id:
            break
        if i in (pad_id, sos_id):
            continue
        clean.append(int(i))
    return bpe.decode(clean, skip_special_tokens=True).strip()


def beam_search(step, state, sos_id, eos_id, pad_id, bpe, k=4, max_len=40):
    beams = [([sos_id], 0.0, state)]
    done = []
    for _ in range(max_len):
        cand = []
        for seq, score, st in beams:
            logits, new_st = step(seq, st)
            logp = torch.log_softmax(logits, -1).clone()
            logp[[pad_id, sos_id]] = -1e9
            vals, ids = logp.topk(k)
            for v, i in zip(vals.tolist(), ids.tolist()):
                cand.append((seq + [i], score + v, new_st))
        cand.sort(key=lambda c: c[1] / len(c[0]), reverse=True)
        beams = []
        for c in cand:
            if c[0][-1] == eos_id:
                done.append(c)
            else:
                beams.append(c)
            if len(beams) == k:
                break
        if len(done) >= k:
            break
    best = max(done + beams, key=lambda c: c[1] / len(c[0]))
    return decode_bpe(bpe, best[0][1:], pad_id, sos_id, eos_id)


# Model 1: GRU Seq2Seq + Bahdanau Attention (packed padding)
class GRUEncoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, num_layers, dropout, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(emb_dim, hid_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)

    def forward(self, src):
        emb = self.dropout(self.embedding(src))
        lengths = (src != self.embedding.padding_idx).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        outputs, hidden = self.gru(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True, total_length=src.size(1))
        return outputs, hidden


class BahdanauAttention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.w_enc = nn.Linear(hid_dim, hid_dim)
        self.w_dec = nn.Linear(hid_dim, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, enc_outputs, dec_hidden_top, src_pad_mask):
        energy = torch.tanh(self.w_enc(enc_outputs) + self.w_dec(dec_hidden_top).unsqueeze(1))
        scores = self.v(energy).squeeze(-1).masked_fill(src_pad_mask, -1e9)
        w = torch.softmax(scores, dim=-1)
        return torch.bmm(w.unsqueeze(1), enc_outputs).squeeze(1), w


class GRUDecoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, num_layers, dropout, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.attention = BahdanauAttention(hid_dim)
        self.gru = nn.GRU(emb_dim + hid_dim, hid_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.fc_out = nn.Linear(hid_dim + hid_dim + emb_dim, vocab_size)

    def forward(self, input_tok, hidden, enc_outputs, src_pad_mask):
        emb = self.dropout(self.embedding(input_tok)).unsqueeze(1)
        ctx, w = self.attention(enc_outputs, hidden[-1], src_pad_mask)
        out, hidden = self.gru(torch.cat([emb, ctx.unsqueeze(1)], dim=-1), hidden)
        return self.fc_out(torch.cat([out.squeeze(1), ctx, emb.squeeze(1)], dim=-1)), hidden, w


class GRUSeq2Seq(nn.Module):
    def __init__(self, vocab_size, emb_dim=256, hid_dim=256, num_layers=2, dropout=0.25, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = GRUEncoder(vocab_size, emb_dim, hid_dim, num_layers, dropout, pad_id)
        self.decoder = GRUDecoder(vocab_size, emb_dim, hid_dim, num_layers, dropout, pad_id)


@torch.no_grad()
def generate_gru(model, bpe, text, device, strategy="beam", temperature=0.7, top_p=0.9):
    pad_id, sos_id, eos_id = bpe.token_to_id("<pad>"), bpe.token_to_id("<sos>"), bpe.token_to_id("<eos>")
    model.eval()
    src = torch.tensor([encode_source(bpe, text, sos_id, eos_id)], dtype=torch.long, device=device)
    enc, h = model.encoder(src)
    src_pad = (src == pad_id)

    if strategy == "beam":
        def step(seq, st):
            x = torch.tensor([seq[-1]], dtype=torch.long, device=device)
            logits, new_h, _ = model.decoder(x, st, enc, src_pad)
            return logits[0], new_h
        return beam_search(step, h, sos_id, eos_id, pad_id, bpe, k=4, max_len=40)

    tok = torch.tensor([sos_id], dtype=torch.long, device=device)
    gen = []
    for _ in range(40):
        logits, h, _ = model.decoder(tok, h, enc, src_pad)
        s = logits[0]
        if strategy == "top-p":
            nid = sample_next_token(s, pad_id, sos_id, temperature, top_p, 1.2, gen, 2)
        else:
            s = s.clone()
            s[pad_id] = -1e9
            s[sos_id] = -1e9
            s = block_repeated_ngrams(apply_repetition_penalty(s, gen, 1.2), gen, 2)
            nid = s.argmax(-1).item()
        if nid == eos_id:
            break
        gen.append(nid)
        tok = torch.tensor([nid], dtype=torch.long, device=device)
    return decode_bpe(bpe, gen, pad_id, sos_id, eos_id)


# Model 2: Transformer From Scratch (scaled embedding init)
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=256, dropout=0.15):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.15):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        s = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if mask is not None:
            s = s.masked_fill(mask == 0, -1e9)
        a = self.dropout(torch.softmax(s, dim=-1))
        return torch.matmul(a, v), a


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.15):
        super().__init__()
        self.d_model, self.n_heads, self.d_k = d_model, n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn = ScaledDotProductAttention(dropout)

    def forward(self, q, k, v, mask=None):
        B = q.size(0)
        Q = self.w_q(q).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(k).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(v).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        ctx, w = self.attn(Q, K, V, mask)
        return self.w_o(ctx.transpose(1, 2).contiguous().view(B, -1, self.d_model)), w


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.15):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.15):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1, self.norm2, self.dropout = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.Dropout(dropout)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, src_mask)[0]))
        return self.norm2(x + self.dropout(self.ffn(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.15):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1, self.norm2, self.norm3, self.dropout = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask, tgt_mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, tgt_mask)[0]))
        x = self.norm2(x + self.dropout(self.cross_attn(x, enc_out, enc_out, src_mask)[0]))
        return self.norm3(x + self.dropout(self.ffn(x)))


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, num_layers, d_ff, max_len, dropout, pad_id):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.embedding.weight, std=d_model ** -0.5)
        with torch.no_grad():
            self.embedding.weight[pad_id].zero_()
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)])

    def forward(self, src, src_mask):
        x = self.pos_enc(self.embedding(src) * math.sqrt(self.d_model))
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, num_layers, d_ff, max_len, dropout, pad_id):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.embedding.weight, std=d_model ** -0.5)
        with torch.no_grad():
            self.embedding.weight[pad_id].zero_()
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)])

    def forward(self, tgt, enc_out, src_mask, tgt_mask):
        x = self.pos_enc(self.embedding(tgt) * math.sqrt(self.d_model))
        for layer in self.layers:
            x = layer(x, enc_out, src_mask, tgt_mask)
        return x


class ScratchTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=4, num_layers=2, d_ff=512, max_len=136, dropout=0.15, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = TransformerEncoder(vocab_size, d_model, n_heads, num_layers, d_ff, max_len, dropout, pad_id)
        self.decoder = TransformerDecoder(vocab_size, d_model, n_heads, num_layers, d_ff, max_len, dropout, pad_id)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def make_src_mask(self, src):
        return (src != self.pad_id).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt):
        T = tgt.size(1)
        pad_mask = (tgt != self.pad_id).unsqueeze(1).unsqueeze(2)
        causal_mask = torch.tril(torch.ones((T, T), device=tgt.device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
        return pad_mask & causal_mask


@torch.no_grad()
def generate_transformer(model, bpe, text, device, strategy="beam", temperature=0.7, top_p=0.9):
    pad_id, sos_id, eos_id = bpe.token_to_id("<pad>"), bpe.token_to_id("<sos>"), bpe.token_to_id("<eos>")
    model.eval()
    src = torch.tensor([encode_source(bpe, text, sos_id, eos_id)], dtype=torch.long, device=device)
    mask = model.make_src_mask(src)
    enc = model.encoder(src, mask)

    if strategy == "beam":
        def step(seq, st):
            x = torch.tensor([seq], dtype=torch.long, device=device)
            return model.fc_out(model.decoder(x, enc, mask, model.make_tgt_mask(x))[0, -1]), st
        return beam_search(step, None, sos_id, eos_id, pad_id, bpe, k=4, max_len=40)

    gen = [sos_id]
    for _ in range(40):
        x = torch.tensor([gen], dtype=torch.long, device=device)
        s = model.fc_out(model.decoder(x, enc, mask, model.make_tgt_mask(x))[0, -1])
        if strategy == "top-p":
            nid = sample_next_token(s, pad_id, sos_id, temperature, top_p, 1.2, gen[1:], 2)
        else:
            s = s.clone()
            s[pad_id] = -1e9
            s[sos_id] = -1e9
            s = block_repeated_ngrams(apply_repetition_penalty(s, gen[1:], 1.2), gen[1:], 2)
            nid = s.argmax(-1).item()
        if nid == eos_id:
            break
        gen.append(nid)
    return decode_bpe(bpe, gen, pad_id, sos_id, eos_id)


# Model 3: mBART-large-50 + LoRA adapter
@torch.no_grad()
def generate_mbart(model, tokenizer, text, lang, device, strategy="beam", temperature=0.7, top_p=0.9):
    model.eval()
    code = CODES[lang]
    tokenizer.src_lang = code
    x = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN_MBART).to(device)
    bos = tokenizer.convert_tokens_to_ids(code)
    if strategy == "top-p":
        out = model.generate(**x, forced_bos_token_id=bos, max_new_tokens=48, do_sample=True, top_p=top_p, temperature=max(temperature, 0.1), no_repeat_ngram_size=3)
    elif strategy == "greedy":
        out = model.generate(**x, forced_bos_token_id=bos, max_new_tokens=48, num_beams=1, no_repeat_ngram_size=3)
    else:
        out = model.generate(**x, forced_bos_token_id=bos, max_new_tokens=48, num_beams=4, no_repeat_ngram_size=3)
    return tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()


def load_fast_models(repo_id):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bpe_path = hf_hub_download(repo_id=repo_id, filename="bpe_tokenizer_v2.json")
    gru_path = hf_hub_download(repo_id=repo_id, filename="gru_v2_best.pt")
    tf_path = hf_hub_download(repo_id=repo_id, filename="scratch_tf_v2_best.pt")
    bpe = Tokenizer.from_file(bpe_path)
    vocab_size, pad_id = bpe.get_vocab_size(), bpe.token_to_id("<pad>")

    gru_model = GRUSeq2Seq(vocab_size=vocab_size, emb_dim=256, hid_dim=256, num_layers=2, dropout=0.25, pad_id=pad_id).to(device)
    gru_model.load_state_dict(torch.load(gru_path, map_location=device))
    gru_model.eval()

    tf_model = ScratchTransformer(vocab_size=vocab_size, d_model=256, n_heads=4, num_layers=2, d_ff=512, max_len=MAX_LEN_BPE + 8, dropout=0.15, pad_id=pad_id).to(device)
    tf_model.load_state_dict(torch.load(tf_path, map_location=device))
    tf_model.eval()
    return {"device": device, "bpe": bpe, "gru": gru_model, "tf": tf_model}


def load_mbart_lora(repo_id):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snap = snapshot_download(repo_id=repo_id, allow_patterns=["mbart_lora_adapter/*"])
    adapter_dir = os.path.join(snap, "mbart_lora_adapter")
    tok = AutoTokenizer.from_pretrained(adapter_dir)
    tok.truncation_side = "left"
    base = AutoModelForSeq2SeqLM.from_pretrained(MBART_BASE, low_cpu_mem_usage=True, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, adapter_dir).to(device)
    model.eval()
    gc.collect()
    return {"mbart": model, "mbart_tok": tok, "device": device}
