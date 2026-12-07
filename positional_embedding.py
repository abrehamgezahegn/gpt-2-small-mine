import torch

input_ids = torch.tensor([2, 3, 5, 1, 1, 2])
vocab_size = 8
output_dim = 3

torch.manual_seed(123)

embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

print(embedding_layer.weight)
print(embedding_layer(torch.tensor([3])))
print(embedding_layer(input_ids))

# tensor([[-0.2196, -0.3792, -0.1606],
#         [-0.4015,  0.6957, -1.8061],
#         [-1.6033, -0.7849, -1.4096],
#         [-0.5880,  0.3486,  0.6603], this
#         [-0.5880,  0.3486,  0.6603], and this are identical
#         [-0.2196, -0.3792, -0.1606]], grad_fn=<EmbeddingBackward0>)


# we can see that we have identical embedding values
# for the same token in different position


# Let's use a realistic example

vocab_size = 50257
output_dim = 256

token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

print(token_embedding_layer)
print(token_embedding_layer.weight)

# token_embedding = token_embedding_layer()

# Encoding word positions
