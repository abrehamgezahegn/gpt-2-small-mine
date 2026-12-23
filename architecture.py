import tiktoken
import torch
from torch import nn

GPT_CFG = {
    "n_layers": 10,
    "vocab_size": 50_257,
    "emb_dim": 768,
    "drop_rate": 0.1,
    "context_length": 1024,
}


class DummyTransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x


class DummmyLayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()

        print(emb_dim)

    def forward(self, x):
        return x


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

gelu, relu = GELU(), nn.ReLU()

x = torch.linspace(-3, 3, 100)
y_gelu, y_relu = gelu(x), relu(x)
import ipdb

ipdb.set_trace()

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


torch.set_printoptions(sci_mode=False)
batch_example = torch.rand(2, 5)
norm = LayerNorm(batch_example.shape[-1])
batch_example_norm = norm(batch_example)
mean = batch_example_norm.mean(dim=-1, keepdim=True)
var = batch_example_norm.var(dim=-1, unbiased=False, keepdim=True)
import ipdb

ipdb.set_trace()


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


ffn = FeedForward(GPT_CFG)
x = torch.rand(2, 3, 768)

out = ffn(x)
import ipdb

ipdb.set_trace()


class DummyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(
            *[DummyTransformerBlock() for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])

        """"
        Out head last dimension has size of vocab size because it 
        output the probability of each voab item
        """
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"])

    def forward(self, in_idx):

        # ipdb.set_trace()
        batch, seq_len = in_idx.shape

        tok_emb = self.tok_emb(in_idx)
        # (2, 4, 768)
        pos_emb = self.pos_emb(torch.arange(seq_len, device=in_idx.device))

        x = tok_emb + pos_emb
        # (2, 4, 768)

        x = self.drop_emb(x)
        x = self.trf_blocks(x)

        import ipdb

        ipdb.set_trace()
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


tokenizer = tiktoken.get_encoding("gpt2")

batch = []

txt1 = "Every effort moves you"
txt2 = "Every day holds a"


import ipdb

ipdb.set_trace()
txt1_tokens = tokenizer.encode(txt1)
txt2_tokens = tokenizer.encode(txt2)

batch.append(torch.tensor(txt1_tokens))
batch.append(torch.tensor(txt2_tokens))

ipdb.set_trace()


batch = torch.stack(batch, dim=0)


ipdb.set_trace()


torch.manual_seed(123)
model = DummyGPTModel(GPT_CFG)

logits = model(batch)
print("Output shape: ", logits.shape)
print("Output: ", logits)
