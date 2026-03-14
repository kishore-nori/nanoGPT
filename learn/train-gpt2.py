from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F
import math # for sqrt

#---------------------------------------------------------

@dataclass
class GPTConfig:
    block_size: int = 1024 
    # context size, number of tokens in each example, max sequence length
    vocab_size: int = 50257 # number of token types
    n_layer: int = 12 # number of layer blocks
    n_head: int = 12 # number of attn heads in each block/layer
    n_embd: int = 768 # embedding dimension (commonly referred to as `d_model`)
    dropout: float = 0.0
    bias: bool = True

class CausalSelfAttention(nn.Module):
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        # following the conv from GPT2 as shown by the printed weights
        
        # c probably means coefficients
        # query, key and value projections in a single tensor concat in dim=1
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        
        # output project matrix after concat from all the heads
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        
        self.n_head = config.n_head # nh
        self.n_embd = config.n_embd # T
        self.head_size = config.n_embd // config.n_head # hs
        
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        
        self.register_buffer(
            "bias", 
            torch.tril(
                torch.ones(config.block_size, config.block_size)
            ).view(1, 1, config.block_size, config.block_size)
        )
        
    def forward(self, x):
        B, T, C = x.size() # x.shape
        qkv = self.c_attn(x) # (B,T,C) x (C, 3C) ---> (B,T,3C)
        q, k, v = qkv.split(self.n_embd, dim=2)
        
        # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, self.head_size).transpose(1,2)
        k = k.view(B, T, self.n_head, self.head_size).transpose(1,2)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1,2)
        
        # (B, nh, T, T) attention
        # attn = (q @ k.transpose(-2, -1))/math.sqrt(q.size(-1))
        
        # attn = attn.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        # attn = F.softmax(attn, dim=-1)
        # attn = self.attn_dropout(attn)
        
        # y = attn @ v # (B, nh, T, hs)
        
        # flash attention
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        
        # collecting/concatenating the outputs from all heads for each token
        y = y.transpose(1,2).contiguous().view(B,T,C)
        
        y = self.resid_dropout(self.c_proj(y))
        
        return y

class MLP(nn.Module):
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x
    
class Block(nn.Module):
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)
    
    def forward(self, x):
        x = x + self.attn(self.ln_1(x)) # prenorm
        x = x + self.mlp(self.ln_2(x)) # prenorm
        return x
    
class GPT(nn.Module):
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd), # token embds
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd)
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # unembedding layer/block
        
        # weight sharing scheme
        self.transformer.wte.weight = self.lm_head.weight
        
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        std = 0.02
        if isinstance(module, nn.Linear):
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                # 2 * n_layer number of residual addition
                # hence dividing by its sqrt to control the std 
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            # 1/sqrt(d_model) as suggested by Xavier init is close to 0.02
            # d_model is essentially the number of features of the model
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
    
    def forward(self, idx, targets=None):
        # idx is the list of token indices in the vocab
        B, T = idx.size()
        assert T <= self.config.block_size
        
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device) # (T,)
        pos_emb = self.transformer.wpe(pos) # (T, n_embd)
        tok_emb = self.transformer.wte(idx) # (B, T, n_embd)
        x = tok_emb + pos_emb
        
        for block in self.transformer.h:
            x = block(x)
        
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x) # (B, T, vocab_size)
        
        loss = None
        if targets is not None:
            # logits[-1, logits.size(-1)] flattens out all tokens 
            # (B*T) x vocab_size, targets is (B*T)
            # this does softmax inside
            # see that targets is a vector of indices but logits is a
            # distribution that is converted into probabilities for each token
            # in the vocabulary
            # essentially this is a token wise loss over each example and batch
            
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )        
        
        return logits, loss
    
    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {} # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        config_args['bias'] = True # always True for GPT model checkpoints
        # we can override the dropout rate, if desired
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

#-----------------------------------------------------------------
## more formal dataloader

import os
import tiktoken

# # 1. Define a specific directory for the cache
# cache_dir = "./tiktoken_cache"
# os.makedirs(cache_dir, exist_ok=True)

# # 2. Set the environment variable BEFORE importing/using the encoding
# os.environ["TIKTOKEN_CACHE_DIR"] = cache_dir

# # 3. Request the encoding. This will download the files and save them to your cache_dir.
# enc = tiktoken.get_encoding('gpt2')

# print(f"Files downloaded and cached successfully in: {os.path.abspath(cache_dir)}")

# import sys; sys.exit(0)
os.environ["TIKTOKEN_CACHE_DIR"] = "./tiktoken_cache"

class DataLoaderLite:
    def __init__(self, B, T):
        self.B = B
        self.T = T
        
        # load the data file convert to tokens and store
        with open("input.txt", 'r') as f:
            text = f.read()
        
        enc = tiktoken.get_encoding('gpt2')
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens)
        
        print(f"loaded {len(self.tokens)} tokens")
        print(f"1 epoch = {len(self.tokens) // (B * T)} batches")
        
        # state of the loader
        self.current_position = 0
        
    def next_batch(self):
        B, T = self.B, self.T
        i = self.current_position
        buf = self.tokens[i : i + B*T + 1]
        x = buf[:-1].view(B, T) # inputs
        y = buf[1:].view(B, T) # targets
        
        self.current_position += B*T
        
        # out of bounds handlling by reset to beginning of the text
        if self.current_position + (B*T + 1) > len(self.tokens):
            self.current_position = 0
        
        return x, y

# dataloader = DataLoaderLite(B = 4, T = 32)
# print(dataloader.tokens.shape)
# import sys; sys.exit(0)
#----------------------------------------------------------------
## training

import time

# performance
torch.set_float32_matmul_precision('high') # 'high' for TF32

model = GPT(GPTConfig(vocab_size=50304))
print("number of parameters:", int(sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6), "M") # 124 M model
# without the weight tying scheme this becomes 163 M

# import code; code.interact(local=locals())

torch.manual_seed(1337)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)

# performance
model.to(device)
torch.compile(model)
# model = torch.compile(model)
# throws cuda_utils.c:7:10: fatal error: Python.h: No such file or directory
# include <Python.h>
#          ^~~~~~~~~~
# compilation terminated.


# dataloader = DataLoaderLite(B = 4, T = 32)
dataloader = DataLoaderLite(B = 16, T = 1024) # GPT2 config
print(f"number of unique tokens: {len(torch.unique(dataloader.tokens))}/{50304} and with a total of {len(dataloader.tokens)} in the dataset")
# import sys; sys.exit(0)

# watch -n 0.1 nvidia-smi
# optimize!
optimizer = torch.optim.AdamW(
    model.parameters(), lr=3e-4, betas=(0.9,0.95), eps=1e-8
)

for i in range(50):
    t0 = time.time()
    x, y = dataloader.next_batch()
    x, y = x.to(device), y.to(device)
    # performance, mixed precision with bfloat16
    optimizer.zero_grad()
    # optimizer.zero_grad(set_to_none=True)
    # logits, loss = model(x, y)
    
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        logits, loss = model(x, y)
    # import code; code.interact(local=locals())
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, norm_type=2)
    # https://stackoverflow.com/questions/76838254/an-example-of-how-pytorch-clip-grad-norm-works
    
    optimizer.step()
    torch.cuda.synchronize() # nvidia-smi
    t1 = time.time()
    dt = (t1 - t0) * 1000 # time in ms
    tokens_per_sec = (dataloader.B * dataloader.T) / (t1 - t0)
    print(f"step {i:4d} | loss: {loss.item():.6f} | norm: {norm:.4f} | dt: {dt:.2f}ms | tok/sec: {tokens_per_sec:.2f}")

import sys; sys.exit(0)
    
#-----------------------------------------------------------------
## data preprocessing and loading for pretraining ##

torch.manual_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

import tiktoken
enc = tiktoken.get_encoding('gpt2')

with open('input.txt', 'r') as f:
    text = f.read()
data = text[:1000] # first 1000 characters

tokens = enc.encode(data)
B, T = 4, 32
buf = torch.tensor(tokens[:B*T + 1])
buf = buf.to(device)
x = buf[:-1].view(B,T)
y = buf[1:].view(B,T)

# get logits
model = GPT(GPTConfig())
print("number of parameters:", int(sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6), "M") # 124 M model
# without the weight tying scheme this becomes 163 M

model.to(device)
# logits, loss = model(x, y) # B, T, vocab_size

# single mini-batch so we would expect the model to overfit or memorize this

# optimize!
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
for i in range(50):
    optimizer.zero_grad()
    logits, loss = model(x, y)
    loss.backward()
    optimizer.step()
    print(f"step {i}, loss: {loss.item()}")

import sys; sys.exit(0)

# we want our output logits/probabilities initially to be roughly uniform
# over the vocabulary so that we are not favouring any of the particular tokens
print(loss)
print(loss.detach().item())

# we expect -ln(1/vocab_size) at initialization
print("random init loss:", -math.log(50257))


    
#-----------------------------------------------------------------
## testing by loading available weights from huggingface ##
num_return_sequences = 5
max_length = 30
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"The device is {device}")

model = GPT.from_pretrained('gpt2')
# model = GPT(GPTConfig()) # should give random completions
model.eval()
model.to(device)

import tiktoken
enc = tiktoken.get_encoding('gpt2')
tokens = enc.encode("Hello, I'm a language model,")
tokens = torch.tensor(tokens, dtype=torch.long) # (8,)
tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1)
x = tokens.to(device)
print(x.shape)

torch.manual_seed(1729)
while x.size(1) < max_length:
    with torch.no_grad():
        logits = model(x)
        logits = logits[:,-1,:]
        probs = F.softmax(logits, dim=-1)
        
        topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
        
        ix = torch.multinomial(topk_probs, 1)
        
        xcol = torch.gather(topk_indices, -1, ix)
        x = torch.cat((x, xcol), dim=1)

for i in range(num_return_sequences):
    tokens = x[i, :max_length].tolist()
    decoded = enc.decode(tokens)
    print(">", decoded)