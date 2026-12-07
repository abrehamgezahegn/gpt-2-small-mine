import re

with open("the-verdict.txt") as f:
    raw_text = f.read()

preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
preprocessed = [item for item in preprocessed if item.strip()]

all_unique_words = sorted(set(preprocessed))
all_unique_words.extend(["<|unk|>", "<|endoftext|>"])
# print(all_unique_words[-10:])
vocab_size = len(all_unique_words)


vocab = {token: integer for integer, token in enumerate(all_unique_words)}

inverted = {i: item for i, item in vocab.items()}
# print(vocab)


for i, item in enumerate(vocab.items()):
    if i > 50:
        break


class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_string = {i: item for item, i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item for item in preprocessed if item.strip()]
        preprocessed = [
            item if item in self.str_to_int else "<|unk|>" for item in preprocessed
        ]
        ids = [self.str_to_int[item] for item in preprocessed]
        return ids

    def decode(self, ids):
        text = [self.int_to_string[id] for id in ids]
        text = " ".join(text)
        text = re.sub(r'\s+([,.?!"()\'])', r"\1", text)
        return text


# print(vocab.items())
tokenizer = SimpleTokenizerV1(vocab)

text = (
    """It's the last he painted, you know,"  Mrs. Gisburn said with pardonable pride."""
)
ids = tokenizer.encode(text)

text_d = tokenizer.decode(ids)

# print(ids)
# print(text_d)


text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."

text = f"{text1} <|endoftext|> {text2}"


print("text ", text)
ids = tokenizer.encode(text)

print("ids ", ids)

text_d = tokenizer.decode(ids)

print("decoded text ", text_d)
