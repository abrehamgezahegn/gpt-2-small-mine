"""
Self attention with trainable wieghts
"""

import torch
from torch import nn


class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out, W_query=None, W_key=None, W_value=None):
        super().__init__()

        # initialize weight matrices
        self.W_query = (
            W_query if W_query != None else nn.Parameter(torch.rand(d_in, d_out))
        )
        print("v1 W_queries ", self.W_query)
        self.W_key = W_key if W_key != None else nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = (
            W_value if W_value != None else nn.Parameter(torch.rand(d_in, d_out))
        )

    def forward(self, x):
        """compute queries, keys, values for all vectors"""
        queries = x @ self.W_query
        print("v1 queries ", queries, "shape: ", queries.shape)
        keys = x @ self.W_key
        values = x @ self.W_value

        # compute attention score
        """
        how much the queries attend to the keys
        """
        att_scores = queries @ keys.T

        d = keys.shape[-1]

        # att_weights_non_norm = torch.softmax(att_scores, dim=-1)

        # print("att_weights_non_norm ", att_weights_non_norm)
        # print()
        # print()

        """ # compute attention weight"""
        att_weights = torch.softmax(att_scores / (d**0.5), dim=-1)
        """we divide the scores by d**0.5 to avoid very low values"""

        # print("att_weights ", att_weights)
        # print()
        # print()

        """# compute context vector (attention weight @ values)"""
        context_vec = att_weights @ values

        return context_vec


torch.manual_seed(123)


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

# embedding size of input
d_in = input_vectors.shape[-1]

# output embedding size ( not sure how this is decided)
d_out = 2


self_attention = SelfAttention_v1(d_in, d_out)

cv = self_attention.forward(input_vectors)

print("cv: ", cv)


"""
In this v2 class we use nn.Linear to initialize the
weight matrices. It's more optimized initializing scheme.
It's more stable and effective. 
"""


class SelfAttentin_v2(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        print(
            "v2 w_queries ", self.W_query.weight, "shape: ", self.W_query.weight.shape
        )
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        queries = self.W_query(x)
        print("v2 queries ", queries, "shape: ", queries.shape)
        keys = self.W_key(x)
        values = self.W_value(x)

        att_scores = queries @ keys.T

        d = keys.shape[-1]

        att_weights = torch.softmax(att_scores / d**0.5, dim=-1)

        cv = att_weights @ values

        return cv


torch.manual_seed(789)
self_attention_v2 = SelfAttentin_v2(d_in, d_out)

cv2 = self_attention_v2.forward(input_vectors)
print(cv2)


"""
Let's give v1 class these weights and assert that the 
context vector comes out the same
"""
W_query = self_attention_v2.W_query.weight
W_key = self_attention_v2.W_key.weight
W_value = self_attention_v2.W_value.weight


self_att_v1 = SelfAttention_v1(d_in, d_out, W_query.T, W_key.T, W_value.T)
cv1 = self_att_v1.forward(input_vectors)
print("cv ", cv1)

assert cv1.equal(cv2) == True
