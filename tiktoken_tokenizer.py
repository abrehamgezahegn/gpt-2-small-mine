import tiktoken

with open("./the-verdict.txt", "r", encoding="utf-8") as f:
    text = f.read()


enc = tiktoken.get_encoding("o200k_base")

enc_text = enc.encode(text)
enc_sample = enc_text[50:]

context_size = 4
x = enc_sample[:context_size]
y = enc_sample[1 : context_size + 1]
print("encode sample: ", enc_sample[0:10])
print("text: ", enc.decode(enc_sample[0:10]))
print(len(enc_text))
print(x)
print(y)

for i in range(1, context_size + 1):
    input_text = enc_sample[:i]
    target = enc_sample[i]
    print(f"{input_text} ===> {target}")
    # print("target ", target)

for i in range(1, context_size + 1):
    input_text = enc.decode(enc_sample[:i])
    target = enc.decode([enc_sample[i]])
    print(f"{input_text} ===> {target}")

# text = (
#     "Hello, do you like tea? <|endoftext|> In the sunlit terracesof someunknownPlace."
# )


# enc = tiktoken.get_encoding("o200k_base")

# ids = enc.encode(text, allowed_special={"<|endoftext|>"})


# print("ids ", ids)

# text = enc.decode(ids)
# print("text ", text)


# text = "Hello, do you like tea? <|endoftext|> pokokokokok In the sunlit terracesof someunknownPlace."


# enc = tiktoken.get_encoding("o200k_base")

# ids = enc.encode(text, allowed_special={"<|endoftext|>"})


# print("ids ", ids)

# text = enc.decode(ids)
# print("text ", text)


# text = "Akwirw ier"

# enc = tiktoken.get_encoding("o200k_base")

# ids = enc.encode(text)

# print(ids)

# text = enc.decode(ids)

# print(text)
