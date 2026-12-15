import torch

"""
What we have here is a basic self attention layer of transformer
we computer context vector for each input vector
it's simple because the layer's wieght are not trainable
"""

# text = "Your journey starts with one step"
input_vectors = torch.tensor(
    [
        [0.43, 0.15, 0.89],  # Your (x^1)
        [0.55, 0.87, 0.66],  # journey (x^2)
        [0.57, 0.85, 0.64],  # starts (x^3)
        [0.22, 0.58, 0.33],  # with (x^4)
        [0.77, 0.25, 0.10],  # one (x^5)
        [0.05, 0.80, 0.55],  # step (x^6)
    ]
)

"""
For reproduciable numbers and simplicity, we are going
to use fixed numbers for input_vectors
the book I am following uses the above exact numbers. But
more realistic approach uses the data loader

context_length = 6
vocab_size = 50257

data_loader = create_dataloader_v1(
    batch_size=1,
    max_length=context_length,
    stride=context_length,
    text=text,
    shuffle=False,
)

data_iter = iter(data_loader)
input_tokens, target_tokens = next(data_iter)
input_tokens = input_tokens[0]

print("input tokens ", input_tokens)

token_embedding_layer = torch.nn.Embedding(vocab_size, context_length)

input_vectors = token_embedding_layer(input_tokens)
print("input vectors shape: ", input_vectors.shape)
print("input vectors: ", input_vectors)
"""


attention_scores = torch.empty(6, 6)

for i, x_i in enumerate(input_vectors):
    for j, x_j in enumerate(input_vectors):
        attention_scores[i, j] = torch.dot(x_i, x_j)


print("attention score: ", attention_scores)

x0_attention_score = attention_scores[0]
print("first: ", x0_attention_score)
print("shape: ", x0_attention_score.shape)
print("dim: ", x0_attention_score.ndim)

# attention_wieghts = torch.empty(6, 6)


def softmax_naive(vector):
    return torch.exp(vector) / torch.exp(vector).sum(dim=0)


# attention_weight = softmax_naive(attention_scores)
attention_weights = attention_scores.softmax(dim=-1)

print("atttention weight ", attention_weights)
print("attention_wieght.sum() ", attention_weights.sum(dim=-1))
# [1 , 1, 1, 1, 1, 1]
# because of softmax

# context_vectors = torch.empty(6, 6)
context_vectors = torch.zeros(6, 3)

print("torch.empty(3) ", torch.zeros(3))


context_vectors = torch.zeros(6, 3)


context_vectors = torch.zeros(6, 3)
for i, _ in enumerate(input_vectors):
    cv_i = torch.zeros(3)
    for j, x_j in enumerate(input_vectors):
        # sum of all input vectors multiplied by
        # corresponding attention weight
        # of current vector
        cv_i += x_j * attention_weights[i][j]

    context_vectors[i] = cv_i


"""
Text:        Your    joureny     starts      with    one     step

Input        x1      x2          x3          x4      x5      x6
vector 
x_i is (1,3) 
eg. [0.43, 0.15, 0.89]

Attention    w1                   
weight  
w_i is (3, ) 


Context       x1*w1[0] or x1*w[1][0]
vector            +
              x2*w1[2]
                 +
                 .
                 +
                 .
               x6*w1[6]
                 = 
                cv1 

cv_i is (3, )

"""

print("context vectors ", context_vectors)


# does the same thing
context_vectors = attention_weights @ input_vectors
print("context vectors ", context_vectors)
