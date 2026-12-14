"""
A real language model behind the `Proposer` interface, plus the two things the paper does with it:
supervised fine-tuning on PropEn pairs (Train step, SFT variant) and a *batched* iterative refinement
(Alg. 3) so that a small laptop can run the inner loop in minutes instead of hours.

The model is a Pythia checkpoint with LoRA adapters (PEFT). Only the adapters are trained; they are
also the parameter vector theta that the blackbox-optimisation variant will perturb later.
"""
import gc
import time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

from common.llome_utils import Proposer, format_input, format_output, parse_output, score_or_zero


# ------------------------------------------------------------------ model construction
def load_lora_pythia(name="EleutherAI/pythia-70m", r=8, alpha=16, device=None,
                     target_modules=("query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h")):
    """Pretrained Pythia + LoRA on every linear layer of every block. Returns (model, tokenizer, device)."""
    device = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device)
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=list(target_modules))
    model = get_peft_model(model, cfg)
    return model, tok, device


def free_memory(device):
    """Return cached allocator blocks to the OS between phases (matters on the 8 GB laptop with MPS; harmless on CUDA)."""
    gc.collect()
    if str(device).startswith("mps"): torch.mps.empty_cache()
    elif str(device).startswith("cuda"): torch.cuda.empty_cache()


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ------------------------------------------------------------------ text <-> tokens
def completion_text(y):
    """The target string that follows the prompt: ' [3, 1, ..., 5]' (leading space matches Pythia's BPE)."""
    return " " + format_output(y)


def encode_pairs(tok, X_in, X_out):
    """Tokenise (prompt, completion) pairs. Labels are -100 on the prompt so only the output is learned."""
    eos = tok.eos_token_id
    examples = []
    for x, y in zip(X_in, X_out):
        p = tok(format_input(x))["input_ids"]
        c = tok(completion_text(y))["input_ids"] + [eos]
        examples.append((p + c, [-100] * len(p) + c))
    return examples


def collate(examples, pad_id):
    T = max(len(ids) for ids, _ in examples)
    ids = torch.full((len(examples), T), pad_id, dtype=torch.long)
    lab = torch.full((len(examples), T), -100, dtype=torch.long)
    att = torch.zeros((len(examples), T), dtype=torch.long)
    for i, (a, b) in enumerate(examples):
        ids[i, :len(a)] = torch.tensor(a); lab[i, :len(b)] = torch.tensor(b); att[i, :len(a)] = 1
    return ids, lab, att


# ------------------------------------------------------------------ Train step: SFT (paper Sec. 4.2)
def sft_epochs(model, tok, device, X_in, X_out, epochs=1, batch_size=16, lr=1e-4, weight_decay=0.01,
               seed=0, log_every=50, max_steps=None):
    """One (or a few) epochs of next-token cross-entropy on the completions. AdamW(0.9, 0.999) as in the paper;
    the learning rate is higher than the paper's full-fine-tuning values because only LoRA weights move."""
    rng = np.random.default_rng(seed)
    examples = encode_pairs(tok, X_in, X_out)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay)
    losses, step, t0 = [], 0, time.time()
    model.train()
    for ep in range(epochs):
        order = rng.permutation(len(examples))
        for s in range(0, len(order), batch_size):
            batch = [examples[i] for i in order[s:s + batch_size]]
            ids, lab, att = (t.to(device) for t in collate(batch, pad_id))
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward(); opt.step(); opt.zero_grad()
            losses.append(loss.item()); step += 1
            if log_every and step % log_every == 0:
                print(f"  step {step:5d}  loss {np.mean(losses[-log_every:]):.4f}  ({time.time() - t0:.0f} s)")
            if max_steps and step >= max_steps:
                break
    model.eval()
    return np.array(losses)


# ------------------------------------------------------------------ the policy
class HFProposer(Proposer):
    """pi_theta(y | x) given by a causal LM: prompt '<inc> [x]' -> completion ' [y]'.

    Besides the three single-input calls of `Proposer`, it offers batched versions that the batched
    inner loop uses. Generations that do not parse into a valid length-L sequence over {0..v-1} are
    dropped (and counted, since the paper requires > 90% parsable outputs).
    """

    def __init__(self, model, tok, device, L, v, max_batch=256, ll_batch=16):
        self.model, self.tok, self.device, self.L, self.v = model, tok, device, L, v
        self.max_batch = max_batch          # generation batch (cheap per sequence: KV cache only)
        self.ll_batch = ll_batch            # likelihood batch (expensive: full-vocabulary logits at every position)
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        probe = tok(completion_text(np.full(L, v - 1)))["input_ids"]
        self.max_new_tokens = len(probe) + 4
        self.n_generated = 0; self.n_parsed = 0

    # ---- generation -------------------------------------------------------------------------
    @torch.no_grad()
    def _generate(self, prompts, do_sample, temperature):
        """Decode one completion per prompt string. Returns list of parsed sequences or None."""
        self.model.eval()
        self.tok.padding_side = "left"
        out = []
        for s in range(0, len(prompts), self.max_batch):
            enc = self.tok(prompts[s:s + self.max_batch], return_tensors="pt", padding=True).to(self.device)
            kw = dict(do_sample=True, temperature=float(temperature), top_k=0) if do_sample else dict(do_sample=False)
            gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, pad_token_id=self.pad_id, **kw)
            texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            out += [parse_output(t, self.L, self.v) for t in texts]
        self.n_generated += len(out); self.n_parsed += sum(y is not None for y in out)
        return out

    def sample_batch(self, X, temperature, n):
        """For each row x of X draw n completions; returns a list of arrays (n_valid_i, L)."""
        X = np.atleast_2d(X)
        prompts = [format_input(x) for x in X for _ in range(n)]
        ys = self._generate(prompts, do_sample=True, temperature=temperature)
        return [np.array([y for y in ys[i * n:(i + 1) * n] if y is not None]).reshape(-1, self.L) for i in range(len(X))]

    def greedy_batch(self, X):
        """Greedy completion per row; None where it did not parse."""
        return self._generate([format_input(x) for x in np.atleast_2d(X)], do_sample=False, temperature=1.0)

    # ---- likelihood ---------------------------------------------------------------------------
    @torch.no_grad()
    def log_likelihood_batch(self, X, Ys):
        """log pi_theta(y | x) (sum over completion tokens incl. EOS) for each x in X and each y in Ys[i]."""
        self.model.eval()
        flat = [(x, y) for x, Y in zip(X, Ys) for y in Y]
        if not flat:
            return [np.zeros(0) for _ in X]
        examples = encode_pairs(self.tok, [x for x, _ in flat], [y for _, y in flat])
        ll = []
        for s in range(0, len(examples), self.ll_batch):
            ids, lab, att = (t.to(self.device) for t in collate(examples[s:s + self.ll_batch], self.pad_id))
            logits = self.model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            tgt = lab[:, 1:]
            # log p(token) = logit(token) - logsumexp(all logits); avoids materialising a full log-softmax tensor
            lp = logits.gather(-1, tgt.clamp(min=0)[..., None])[..., 0] - torch.logsumexp(logits, dim=-1)
            ll.append((lp * (tgt != -100)).sum(dim=1).cpu().numpy())
            del logits
        ll = np.concatenate(ll)
        out, k = [], 0
        for Y in Ys:
            out.append(ll[k:k + len(Y)]); k += len(Y)
        return out

    # ---- the plain Proposer interface (single input), for compatibility with notebook 3 -------
    def sample(self, x, temperature, n):
        return self.sample_batch(np.asarray(x)[None], temperature, n)[0]

    def log_likelihood(self, x, Y):
        return self.log_likelihood_batch([np.asarray(x)], [np.atleast_2d(Y)])[0]

    def greedy(self, x):
        y = self.greedy_batch(np.asarray(x)[None])[0]
        return np.asarray(x).copy() if y is None else y

    @property
    def parse_rate(self):
        return self.n_parsed / max(self.n_generated, 1)


# ------------------------------------------------------------------ Alg. 3, batched over seeds
def iterative_refinement_batched(proposer, X_seed, f_seed, n_s=200, n_i=10, n_o=10,
                                 temperatures=(0.6, 0.8, 1.0, 1.2, 1.4, 1.6), verbose=False):
    """Same procedure and same outputs as `llome_utils.iterative_refinement`, but every chain step is one
    batched call over all n_s seeds: a greedy chain, then one sampling chain per temperature in which the
    most likely of the n_o samples is fed forward. No oracle calls."""
    fz = score_or_zero(f_seed)
    order = np.argsort(-fz, kind="stable")[:n_s]
    X = np.asarray(X_seed)[order]
    L = X.shape[1]
    store = {}

    def add(Ys, lls, seeds):
        for Y, ll, sidx in zip(Ys, lls, seeds):
            for y, l in zip(Y, ll):
                key = y.tobytes()
                if key not in store or store[key][0] < l:
                    store[key] = (l, sidx)

    t0 = time.time()
    Xi = X.copy()                                                           # greedy chain
    for _ in range(n_i):
        ys = proposer.greedy_batch(Xi)
        Ys = [np.zeros((0, L), dtype=np.int64) if y is None else y[None] for y in ys]
        lls = proposer.log_likelihood_batch(Xi, Ys)
        add(Ys, lls, order)
        Xi = np.array([Xi[i] if y is None else y for i, y in enumerate(ys)])
    if verbose: print(f"  greedy chain done ({time.time() - t0:.0f} s)")
    for t in temperatures:                                                  # one sampling chain per temperature
        Xi = X.copy()
        for _ in range(n_i):
            Ys = proposer.sample_batch(Xi, t, n_o)
            lls = proposer.log_likelihood_batch(Xi, Ys)
            add(Ys, lls, order)
            Xi = np.array([Xi[i] if len(Y) == 0 else Y[np.argmax(ll)] for i, (Y, ll) in enumerate(zip(Ys, lls))])
        if verbose: print(f"  temperature {t:.1f} chain done ({time.time() - t0:.0f} s)")
    if not store:
        return np.zeros((0, L), dtype=np.int64), np.zeros(0), np.zeros(0, dtype=np.int64)
    cands = np.frombuffer(b"".join(store.keys()), dtype=np.int64).reshape(-1, L)
    logliks = np.array([val[0] for val in store.values()])
    parents = np.array([val[1] for val in store.values()])
    return cands, logliks, parents
