"""
Self attention with trainable wieghts (W_query, W_key and W_value)
"""

import torch
from torch import nn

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


def test_self_att():

    torch.manual_seed(123)

    # embedding size of input
    d_in = input_vectors.shape[-1]

    # output embedding size ( not sure how this is decided)
    d_out = 2

    self_attention = SelfAttention_v1(d_in, d_out)

    cv = self_attention.forward(input_vectors)

    print("cv: ", cv)


class SelfAttentin_v2(nn.Module):
    """
    In this v2 class we use nn.Linear to initialize the
    weight matrices. It's more optimized initializing scheme.
    It's more stable and effective.
    """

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


def test_self_attention_v2():
    # embedding size of input
    d_in = input_vectors.shape[-1]

    # output embedding size ( not sure how this is decided)
    d_out = 2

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

    """
    Now let's introduce casual attention. Where we mask out future tokens ( words in our case ),
    from a token in the attention weight matrix
    """

    queries = self_attention_v2.W_query(input_vectors)
    keys = self_attention_v2.W_key(input_vectors)
    values = self_attention_v2.W_value(input_vectors)

    attention_scores = queries @ keys.T
    attention_weights = torch.softmax(attention_scores / keys.shape[-1] ** 2, dim=-1)
    print("atttention weights ", attention_weights)

    context_length = attention_scores.shape[0]

    mask = torch.tril(torch.ones(context_length, context_length))

    print(mask)

    masked_att_weights = attention_weights * mask

    print("masked attention weights ", masked_att_weights)

    """we renormalize so the sum of each row is 1"""
    summs = masked_att_weights.sum(dim=-1, keepdim=True)

    print("sums ", summs)

    masked_att_weights_1 = masked_att_weights / summs

    print("masked_att_weights_1 ", masked_att_weights_1)

    """
    We can arrive to the same normalized att weights by masking
    the attention score using -Infinity and computing the softmax after.

    Why -Infinity?

    Because when we calculate softmax ( e**x / sum(e**x0 + ... e**x_n).

    If we use 0 instead of -Infinity. The masked values (0) will be replaced with
    e**0 / sum => which is not zero. We want 0.  

    But e**-Infinity is almost zero.
    """

    mask = torch.triu(torch.ones(context_length, context_length), diagonal=1)

    print("mask ", mask)
    print("mask.bool() ", mask.bool())

    masked_att_scores = attention_scores.masked_fill(mask.bool(), -torch.inf)

    """
    a.mask_fill(mask, n):

    replaces values in a with n 
    where corresponding value in mask is True. And leaves the rest 
    of the values alone

    eg.

    a = [[3,4], [1,6]]
    mask = [[False, True], [False, False ]]

    a.masked_fill(mask , -1000)
    = [[3, -1000] , [1,6]]

    """

    print("masked ", masked_att_scores)

    """Now we normalize using softmax"""

    masked_att_weights_2 = torch.softmax(
        masked_att_scores / keys.shape[-1] ** 2, dim=-1
    )

    print("masked atte weights 2 ", masked_att_weights_2)
    print("masked att weight 1 ", masked_att_weights_1)

    # print("all close help: ", help(torch.allclose))
    # print((masked_att_weights_1 - masked_att_weights_2).abs().max())

    assert masked_att_weights_1.allclose(masked_att_weights_2) == True

    context_vector = masked_att_weights_2 @ values

    print("context vector ", context_vector)

    """
    Now let's introduce dropout.

    Dropout randomly dropping units in the attention weight. Effectively
    zeroing them. This prevent the model from overly relying on specific
    attention connctions. 

    And let's it spread it reliance across multiple connections. 

    [A bit fuzzy to me currently]
    """

    torch.manual_seed(123)
    dropout = torch.nn.Dropout(0.5)
    ones = torch.ones(6, 6)

    print("ones ", ones)
    dropped = dropout(ones)
    print("dropped ", dropped)

    """
    The undropped values (units) are scaled up by 1/0.5 = 2. Not sure why yet.
    """

    dropped_masked_att_weights_2 = dropout(masked_att_weights_2)

    print("dropped att weights: ", dropped_masked_att_weights_2)


class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        self.context_length = context_length

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, context_length, embedding_size = x.shape
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)
        print("att scores ", attn_scores)

        mask = torch.triu(
            torch.ones(self.context_length, self.context_length), diagonal=1
        )

        masked_att_scores = attn_scores.masked_fill(mask.bool(), -torch.inf)
        print("masked_att_scores", masked_att_scores)

        att_weights = torch.softmax(masked_att_scores / keys.shape[-1] ** 0.5, dim=-1)

        print("att weights ", att_weights)
        att_weights = self.dropout(att_weights)

        print("dropped out att weights ", att_weights)

        cv = att_weights @ values
        return cv


def test_causal_att():
    batch = torch.stack((input_vectors, input_vectors), dim=0)
    context_length = batch.shape[1]
    d_in = batch.shape[-1]
    d_out = 2

    print("batch shape ", batch.shape[1])

    # ---------------------- Side --------------------------------------#
    a = torch.tensor([[[1, 2, 9], [3, 4, 5]], [[1, 2, 9], [3, 4, 5]]])

    b = a.transpose(0, 2)

    # print("a ", a)
    # print("b ", b)

    # print("a shape ", a.shape)
    # print("b shape ", b.shape)
    # ---------------------- Side --------------------------------------#

    ca = CausalAttention(d_in=d_in, d_out=2, context_length=context_length, dropout=0.0)

    context_vector = ca.forward(batch)
    print("context values ", context_vector)
    print("context values shape ", context_vector.shape)

    """
    What is context vector?


    eg. for (6,6) attention weight and (6,2) values tensor
    first row of attn weight is how much x_1 gives attention to each token.
    first row of values tensor is the value of the first token.

    [cv_1, cv_2, cv_3, cv_4]


    cv_1 is w11 . v1 + w12 . v2 + ... + w16 . v6
        = 0.34 . [0.6, 0.7] + 0.7 . [0.5, 0.2] ...

    if we take the second item  0.7 . [0.5, 0.2]
    it's like x_1 ( token 1) saying, I give 0.7 attention to you,
    tell me your value, let me multiply my attention with it. 

    x_1 keeps asking all the tokens and sums up the result vectors. 
    """


class MultiHeadAttentionWrapper(nn.Module):
    """
    In this simple multi head attention, we simply stack up the casual attention modules,
    calcaulate the context vectors for each and concat the result.

    If we set head = 2, d_out_2, we will have (2,6,4) context vectror.
    2 batches, 6 tokens, and 4 embedding dimentions ( two embedding dimensions concatenated).

    This approach is sequential and computationally expensive.
    """

    def __init__(self, d_in, d_out, context_length, dropout, heads, qkv_bias=False):
        self.heads = [
            CausalAttention(d_in, d_out, context_length, dropout, qkv_bias)
            for item in range(heads)
        ]

    def forward(self, x):
        """
        here we use toch.cat to concat the context vectors at their most inner dim (-1)
        """
        return torch.cat([head.forward(x) for head in self.heads], dim=-1)


def test_mha_v1():
    batch = torch.stack((input_vectors, input_vectors), dim=0)
    context_length = batch.shape[1]
    d_in = batch.shape[-1]
    d_out = 2

    mha_w = MultiHeadAttentionWrapper(d_in, d_out, context_length, dropout=0, heads=2)

    multi_head_cv = mha_w.forward(batch)

    print("multi head att: ", multi_head_cv)
    print("shape: ", multi_head_cv.shape)


class MiultiHeadAttention(nn.Module):
    """
    In this class we will compute the cv for both heads in one go. Making it computationally
    effecient.
    """

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        self.dropout = nn.Dropout(dropout)

        self.head_dim = d_out // num_heads
        self.num_heads = num_heads

        self.out_proj = nn.Linear(d_out, d_out)

        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )
        self.d_out = d_out

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        queries = self.W_query(x)
        # ipdb.set_trace()
        keys = self.W_key(x)
        values = self.W_value(x)
        print("keys before ", keys)
        """
        Here we split the query, key and value embedding dimensions between 
        the number of heads. 

        Eg. 
        queries.shape = (2,6,2)

        tensor([[[ 0.0880, -0.1386],
         [ 0.2808,  0.0425],
         [ 0.2911,  0.0437],
         [ 0.1329,  0.0453],
         [ 0.3952,  0.0535],
         [ 0.0438,  0.0336]],

        [[ 0.0880, -0.1386],
         [ 0.2808,  0.0425],
         [ 0.2911,  0.0437],
         [ 0.1329,  0.0453],
         [ 0.3952,  0.0535],
         [ 0.0438,  0.0336]]], grad_fn=<UnsafeViewBackward0>)

        queries.view(b, num_tokens, self.num_heads, self.head_dim).shape = (2,6,2,1)

        We give each head 1 number in this case.
        tensor([[[[ 0.0880],
          [-0.1386]],

         [[ 0.2808],
          [ 0.0425]],

         [[ 0.2911],
          [ 0.0437]],

         [[ 0.1329],
          [ 0.0453]],

         [[ 0.3952],
          [ 0.0535]],

         [[ 0.0438],
          [ 0.0336]]],


        [[[ 0.0880],
          [-0.1386]],

         [[ 0.2808],
          [ 0.0425]],

         [[ 0.2911],
          [ 0.0437]],

         [[ 0.1329],
          [ 0.0453]],

         [[ 0.3952],
          [ 0.0535]],

         [[ 0.0438],
          [ 0.0336]]]], grad_fn=<ViewBackward0>)


        """
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = keys.view(b, num_tokens, self.num_heads, self.head_dim)

        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        attention_scores = queries @ keys.transpose(2, 3)

        # mask
        mask = torch.triu(torch.ones(num_tokens, num_tokens), diagonal=1)
        attention_scores = attention_scores.masked_fill(mask.bool(), -torch.inf)

        # calculate attention weight
        attention_weights = torch.softmax(
            attention_scores / keys.shape[-1] ** 0.5, dim=-1
        )

        # dropout
        attention_weights = self.dropout(attention_weights)

        context_vector = (attention_weights @ values).transpose(1, 2)

        """
        .contiguous here copies the tensor from memory 
        so that it can be reshaped with view. 

        contiguous().view is identical to .reshape 

        transpose doesn't rewrite the tensor in memory, it just reads it
        in a different stride. Same with .view it just reads it with a stride
        that goes left to right without messing up the order. But if the given 
        stride ( shape ) doesn't make sense for the algorithm, it has 
        to copy the values to a different memory. that's what .contiguous does.

        eg.
        a = torch.arange(6).view(2, 3)
        memory -> [0,1,2,3,4,5]
        stride -> (3,1) 

        a[0, 0] → 0×3 + 0×1 = 0 → memory[0] = 0
        a[0, 1] → 0×3 + 1×1 = 1 → memory[1] = 1    next column: +1
        a[0, 2] → 0×3 + 2×1 = 2 → memory[2] = 2
        a[1, 0] → 1×3 + 0×1 = 3 → memory[3] = 3    next row: +3
        a[1, 1] → 1×3 + 1×1 = 4 → memory[4] = 4
        a[1, 2] → 1×3 + 2×1 = 5 → memory[5] = 5

        print(a) -> [[0,1,2], [3,4,5]]
        Underthe hood pytorch uses the stride to read the values and print them.

        b = a.transpose(3,2)
        memory -> [0,1,2,3,4,5]
        stride -> (1, 3)
        Same approach but using different stride

        print(b) -> [[0,3], [1,4], [2,5]]

        Now:
        print(b.view(6))

        we are asking for [0,3,1,4,2,5]
        so pytorch has to use a stride to print
        [0,1,2,3,4,5] as [0,3,1,4,2,5]

        there is no such stride. so it raises.

        .contiguous() helps here by coping b's values into another 
        memory location in a way that the stride can be applied. Then .contiguous()
        runs on that copy.

        """
        # import ipdb

        # ipdb.set_trace()
        context_vector = context_vector.contiguous().view(b, num_tokens, self.d_out)

        """"
        Mix the head values together
        """
        context_vector = self.out_proj(context_vector)

        return context_vector


def test_mha():
    batch = torch.stack([input_vectors, input_vectors], dim=0)

    context_length = batch.shape[1]
    d_in = batch.shape[-1]
    d_out = 2

    mha = MiultiHeadAttention(d_in, d_out, context_length, dropout=0, num_heads=2)

    mha.forward(batch)
