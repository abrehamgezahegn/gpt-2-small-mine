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
