import tiktoken
import torch
from multi_head_attention import MiultiHeadAttention
from torch import nn

# gpt-2 small
GPT_CFG = {
    "n_layers": 12,  # Number of layers
    "vocab_size": 50_257,
    "emb_dim": 768,
    "context_length": 1024,
    "n_heads": 12,  # Number of attention heads
    "qkv_bias": False,
    "drop_rate_shortcut": 0.1,  # drop rate for shortcut layer
    "drop_rate_mha": 0.2,  # drop rate for multi head attetion
    "drop_rate_emb": 0.15,  # drop rate for embedding
}

# gpt-2-medium
# GPT_CFG = {
#     "n_layers": 24,  # Number of layers
#     "vocab_size": 50_257,
#     "emb_dim": 1024,
#     "context_length": 1024,
#     "n_heads": 16,  # Number of attention heads
#     "qkv_bias": False,
# "drop_rate_shortcut": 0.1,
# "drop_rate_mha": 0.1,
# "drop_rate_emb": 0.1
# }

# gpt-2-large
# GPT_CFG = {
#     "n_layers": 36,  # Number of layers
#     "vocab_size": 50_257,
#     "emb_dim": 1280,
#     "drop_rate": 0.1,
#     "context_length": 1024,
#     "n_heads": 20,  # Number of attention heads
#     "qkv_bias": False,
# "drop_rate_shortcut": 0.1,
# "drop_rate_mha": 0.1,
# "drop_rate_emb": 0.1
# }

# # gpt-2-xl
# GPT_CFG = {
#     "n_layers": 48,  # Number of layers
#     "vocab_size": 50_257,
#     "emb_dim": 1600,
#     "drop_rate": 0.1,
#     "context_length": 1024,
#     "n_heads": 25,  # Number of attention heads
#     "qkv_bias": False,
#     "drop_rate_shortcut": 0.1,
# "drop_rate_mha": 0.1,
# "drop_rate_emb": 0.1
# }


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)

        # norm_x = (x - mean) / (variance + self.eps) ** 0.5
        norm_x = (x - mean) / torch.sqrt(variance + self.eps)

        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        ret = (
            0.5
            * x
            * (
                1
                + torch.tanh(
                    torch.sqrt(torch.tensor(2 / torch.pi))
                    * (x + 0.044715 * torch.pow(x, 3))
                )
            )
        )
        return ret


import matplotlib.pyplot as plt


def plot_actv():
    gelu, relu = GELU(), nn.ReLU()

    x = torch.linspace(-3, 3, 100)
    y_gelu, y_relu = gelu(x), relu(x)

    # ipdb.set_trace()

    plt.figure(figsize=(8, 3))

    for i, (y, label) in enumerate(zip([y_gelu, y_relu], ["GELU", "ReLU"]), 1):
        plt.subplot(1, 2, i)
        plt.plot(x, y)
        plt.title(f"{label} activation function")
        plt.xlabel("x")
        plt.ylabel(f"{label}(x)")
        plt.grid(True)

    plt.tight_layout()
    plt.show()


def test_layer_norm():
    torch.set_printoptions(sci_mode=False)
    batch_example = torch.rand(2, 5)
    norm = LayerNorm(batch_example.shape[-1])
    batch_example_norm = norm(batch_example)
    mean = batch_example_norm.mean(dim=-1, keepdim=True)
    var = batch_example_norm.var(dim=-1, unbiased=False, keepdim=True)

    # ipdb.set_trace()


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        emb_dim = cfg["emb_dim"]
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * 4), GELU(), nn.Linear(emb_dim * 4, emb_dim)
        )

        """
        Linear(in, out)

        takes a tensor with any shape but `in` 
        matching the last dim and converts it to out.

        Eg1.
        layer = nn.Linear(6, 10)
        # in = 6, out = 10

        x.shape = (2, 3 ,6)
        # x.shape[-1] = 6
        layer(x).shape(2,3,10)

        x.shape = (2,4)
        layer(x) will error out because 
        last dim doesn't match the `in` of layer    
        """

    def forward(self, x):
        return self.layers(x)


def test_feed_forward():
    ffn = FeedForward(GPT_CFG)
    x = torch.rand(2, 3, 768)

    out = ffn(x)

    # ipdb.set_trace()


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mha = MiultiHeadAttention(
            dropout=cfg["drop_rate_mha"],
            num_heads=cfg["n_heads"],
            context_length=cfg["context_length"],
            # context_length=6,
            qkv_bias=cfg["qkv_bias"],
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
        )

        self.ff = FeedForward(cfg)
        self.norm_1 = LayerNorm(emb_dim=cfg["emb_dim"])
        self.norm_2 = LayerNorm(emb_dim=cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate_shortcut"])

    def forward(self, x):
        shortcut = x
        x = self.norm_1(x)
        x = self.mha(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm_2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = shortcut + x

        return x


def test_trf_block():
    text_1 = "Dwight you ignorant bum"
    text_2 = "Dwight you ignorant bum"

    tokenizer = tiktoken.get_encoding("gpt2")
    tokens_1 = tokenizer.encode(text_1)
    tokens_2 = tokenizer.encode(text_2)

    tok_emb = nn.Embedding(GPT_CFG["vocab_size"], GPT_CFG["emb_dim"])
    # ipdb.set_trace()

    batch = torch.stack([torch.tensor(tokens_1), torch.tensor(tokens_2)])

    batch = tok_emb(batch)

    trf_block = TransformerBlock(GPT_CFG)

    # ipdb.set_trace()

    out = trf_block(batch)

    # ipdb.set_trace()


test_trf_block()


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate_emb"])
        self.trf_blocks: TransformerBlock = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])

        """"
        Out head last dimension has size of vocab size because it 
        output the probability of each vocab item
        """
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):

        # ipdb.set_trace()
        batch_size, context_length = in_idx.shape

        tok_emb = self.tok_emb(in_idx)
        pos_emb = self.pos_emb(torch.arange(context_length, device=in_idx.device))

        x = tok_emb + pos_emb

        x = self.drop_emb(x)
        x = self.trf_blocks(x)

        # ipdb.set_trace()
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


tokenizer = tiktoken.get_encoding("gpt2")

batch = []

txt1 = "Every effort moves you"
txt2 = "Every day holds a"


# ipdb.set_trace()
txt1_tokens = tokenizer.encode(txt1)
txt2_tokens = tokenizer.encode(txt2)

batch.append(torch.tensor(txt1_tokens))
batch.append(torch.tensor(txt2_tokens))

# ipdb.set_trace()


batch = torch.stack(batch, dim=0)


# ipdb.set_trace()


torch.manual_seed(123)
model = GPTModel(GPT_CFG)

logits = model(batch)
print("Output shape: ", logits.shape)
print("Output: ", logits)


def calcualte_model_size():
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters = {total_params}")

    out_head_params = sum(p.numel() for p in model.out_head.parameters())
    """
    Substracting the out head params from total params is done to account for 
    wieght tying. Weight tying is using the embedding 
    table for out head since both are used for the same purpose. It's not done
    in this version of the GPTModel but we wil eventually do it.
    """
    total_params_gpt_2 = total_params - out_head_params
    print(f"Total gpt2 params {total_params_gpt_2:,}")

    ff_params = 0

    for block in model.trf_blocks:
        for p in block.ff.parameters():
            ff_params += p.numel()

    print(f"feed forward params {ff_params:,}")

    mha_params = 0

    for block in model.trf_blocks:
        for p in block.mha.parameters():
            mha_params += p.numel()

    print(f"mha params {mha_params:,}")

    total_size_bytes = total_params * 4  # flaot32, so 4 bytes
    total_size_mb = total_size_bytes / (1024 * 1024)
    print(f"Total size of model: {total_size_mb:.2f}")


calcualte_model_size()


def generate(idx, max_new_tokens, context_size):

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        # ipdb.set_trace()

        logits = logits[:, -1, :]
        probas = torch.softmax(logits, dim=-1)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)

    return idx


txt1 = "Dwight you ignorant "
tokens = tokenizer.encode(txt1)

batch = torch.stack([torch.tensor(tokens)])

out = generate(batch, 3, 10)
decoded_text = tokenizer.decode(out.squeeze().tolist())

print("Generated text: ", decoded_text)
