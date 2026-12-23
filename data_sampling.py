import torch
from data_loader import create_dataloader_v1

with open("./the-verdict.txt", encoding="utf-8") as f:
    text = f.read()


dataloader = create_dataloader_v1(
    text, batch_size=10, max_length=4, stride=1, shuffle=False
)

data_iter = iter(dataloader)
first_batch = next(data_iter)
second_batch = next(data_iter)
print("first batch: ", first_batch)
print("second batch: ", second_batch)


dataloader = create_dataloader_v1(
    text, batch_size=4, max_length=4, stride=4, shuffle=False
)

data_iter = iter(dataloader)

inputs, targets = next(data_iter)

print("Inputs: ", inputs)
print("Targets: ", targets)


# Embedding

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

import ipdb

ipdb.set_trace()

token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

print(token_embedding_layer)
print(token_embedding_layer.weight)

max_length = 4


dataloader = create_dataloader_v1(
    text, batch_size=8, max_length=max_length, stride=max_length, shuffle=False
)
data_iter = iter(dataloader)

inputs, targets = next(data_iter)
print("input_ids: ", inputs)
print("target_ids: ", targets)
print("inputs shape: ", inputs.shape)


token_embeddings = token_embedding_layer(inputs)

print("token embeddings shape ", token_embeddings.shape)
# [8, 4, 256]
print("token embeddings ", token_embeddings)
# token embeddings
#  tensor([[[ 0.6802, -0.8658,  0.3554,  ...,  0.2981, -1.0365, -0.8160],
#  [-0.7488,  0.1531,  1.0750,  ...,  1.8244,  0.4382, -0.3659],
#  [ 0.8363, -1.5682, -1.5540,  ...,  1.2096, -0.3188, -0.5758],
#  [-0.2773,  0.1254,  1.7587,  ...,  1.2567, -0.2673, -2.6502]],
# ....


# Now let's create a positional embedding layer
context_length = max_length
# context_length = max_length becaue we
# want to create a pos embeddings for every possible position
# a token might be in. In this case max_length


pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)
pos_embeddings = pos_embedding_layer(torch.arange(context_length))


print("torch.arange(context_length) ", torch.arange(context_length))
# tensor([0, 1, 2, 3])

print("pos_embeddings shape: ", pos_embeddings.shape)

print("pos_embeddings ", pos_embeddings)
# pos_embeddings
#  tensor([[ 1.8998, -0.1494, -2.0049,  ...,  1.0383, -1.2938,  0.7926],
#         [-2.1353, -0.5646,  0.2844,  ..., -2.3879, -0.5039,  0.7396],
#         [ 0.0610, -0.2660,  0.9397,  ...,  0.3787,  1.6935,  0.4648],
#         [-1.3003, -0.7067,  0.8994,  ...,  2.4862,  1.2130,  0.0078]],
#        grad_fn=<EmbeddingBackward0>)


input_embeddings = token_embeddings + pos_embeddings

print("input embeddings: ", input_embeddings)
# input embeddings:
#  tensor([[[ 2.5800e+00, -1.0151e+00, -1.6495e+00,  ...,  1.3364e+00,
#           -2.3303e+00, -2.3316e-02],
#          [-2.8841e+00, -4.1151e-01,  1.3594e+00,  ..., -5.6344e-01,
#           -6.5671e-02,  3.7367e-01],
#          [ 8.9728e-01, -1.8342e+00, -6.1426e-01,  ...,  1.5883e+00,
#            1.3747e+00, -1.1105e-01],
#          [-1.5777e+00, -5.8124e-01,  2.6580e+00,  ...,  3.7430e+00,
#            9.4562e-01, -2.6424e+00]],


#  we can see that 2.5800e+00 =  0.6802 + 1.8998
