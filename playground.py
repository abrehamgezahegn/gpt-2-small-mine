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
