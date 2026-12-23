import torch

a = "the cat sat on the mat, while the dog sat on the floor"
a = a.split(" ")

# print(a[0:3])

stride = 2
max_length = 3
for i in range(0, len(a) - max_length, stride):
    print("i: ", i)
    print(f"i + {max_length}: ", i + max_length)

    context = a[i : i + max_length]
    target = a[i + 1 : i + max_length + 1]

    print("context: ", context)
    print("target: ", target)
    print()
    print()


a = torch.empty(10).reshape((2, 5))
print("a ", a)
#
# a = [
#     [0, 0, 0, 0, 0],
#     [0, 0, 0, 0, 0],
# ]
#

print("a dim ", a.dim())
# 2


print("a shape ", a.shape)
# (2,5)


a = torch.tensor([0.5, 0.8, 0.6]) @ torch.tensor([[1.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
# tensor([7.3000, 9.7000])

print(a)

a = torch.tensor([10.0, 20.0, 30.0], dtype=torch.float32)

a = torch.softmax(a, dim=0)


torch.set_printoptions(sci_mode=False, precision=6)
print("unscaled: ", a)


a = torch.tensor([10.0, 20.0, 30.0], dtype=torch.float32)

a = torch.softmax(a / 2, dim=-1)

print("scaled: ", a)


x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
mask = torch.tensor([[False, True], [False, False]])

print(x.masked_fill(mask, 99.0))


import torch

keys = torch.arange(8).view(1, 2, 4)  # b=1, num_tokens=2, d_out=4
print(keys)
print(keys.view(1, 2, 2, 2))  # num_heads=2, head_dim=2

from torch import nn

W_key = nn.Linear(3, 4, bias=False)  # d_in=3, d_out=4 → 2 heads × head_dim 2
print(W_key.weight.shape)


x = torch.randn(2, 2, 6, 1).transpose(1, 2)  # head_dim = 1
print(x.view(2, 6, 2).shape)

y = torch.randn(2, 2, 6, 2)  # head_dim = 2
print(y.view(2, 6, 4).shape)


import torch

a = torch.arange(6).view(2, 3)  # [[0, 1, 2],
#  [3, 4, 5]]
print()
print()
print("a.shape ", a.shape)
print("torch.arange(6) ", torch.arange(6))
print("torch.arange(6).shape ", torch.arange(6).shape)
print("a ", a)
print("a.transpose(0, 1) ", a.transpose(0, 1))
print("a.transpose(0, 1).shape ", a.transpose(0, 1).shape)
print(a.view(3, 2))


# ipdb.set_trace()
emb = torch.nn.Embedding(3, 2)
print(emb.weight)

token_1 = torch.tensor([1])
token_2 = torch.tensor([2])

print(emb(token_1))


input_1 = torch.tensor([1, 4, 3, 5])
input_2 = torch.tensor([3, 6, 5, 9])

inputs = torch.stack([input_1, input_2], dim=-1)
print("inputs ", inputs)


print("1e-5 ", 1e-5)


from torch import nn


class Basic(nn.Module):
    def __init__(self):
        super().__init__()
        lay_1 = nn.Linear(3, 4)
        import ipdb

        ipdb.set_trace()


b = Basic()
