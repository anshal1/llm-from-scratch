import os
import random

import torch
import torch.nn.functional as F

with open("names.txt") as f:
    words = f.read().splitlines()
w_len = len(words)
print(w_len)

chars = sorted(set("".join(words)))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}
vocab_size = len(stoi)

block_size = (
    3  # context length: how many characters do we take to predict the next one?
)


def build_dataset(words):
    # build the dataset
    # X = input, Y = Output
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            # print(''.join(itos[i] for i in context), '--->', itos[ix])
            context = context[1:] + [ix]  # crop and append

    X = torch.tensor(X)
    Y = torch.tensor(Y)
    return X, Y


random.seed(20004)
random.shuffle(words)
n1 = int(0.8 * w_len)
n2 = int(0.9 * w_len)
# training data set
x_train, y_train = build_dataset(words[:n1])
x_dev, y_dev = build_dataset(words[n1:n2])
x_test, y_test = build_dataset(words[n2:])

g = torch.Generator().manual_seed(20004)
no_of_vector_to_rep_char = 30
layer_count = 500
C = torch.randn((27, no_of_vector_to_rep_char), generator=g)

# if os.path.exists("model.pth"):
#     checkpoint = torch.load("model.pth", weights_only=True)
#     C = checkpoint["embedding_layer"]
#     hidden_layer = checkpoint["hidden_layer"]
#     bias = checkpoint["bias"]
#     b2 = checkpoint["bias_2"]
#     w2 = checkpoint["weight"]
#     batch_normalization_gain = checkpoint["batch_normalization_gain"]
#     batch_bias = checkpoint["batch_bias"]
# else:
#     # lookup table C
#     # we have 3 input character and every input is represented by 2 vector so total of 6 vectors, 100 is upto us
#     # this is the hidden layer
#     hidden_layer = (
#         torch.randn(no_of_vector_to_rep_char * block_size, layer_count, generator=g)
#         * (5 / 3)
#         / (no_of_vector_to_rep_char * block_size) ** 0.5
#     )
#     # bias is not needed when doing batch normalization
#     bias = torch.randn(layer_count, generator=g) * 0.01
#     # this is the output layer
#     # making the weight close to zero during initialization
#     w2 = torch.randn((layer_count, 27), generator=g) * 0.01
#     # making the bias to 0 during initialization
#     b2 = torch.randn(27, generator=g) * 0
#     batch_normalization_gain = torch.ones(1, layer_count)
#     batch_bias = torch.zeros(1, layer_count)
#
# bnmean_running = torch.zeros(1, layer_count)
# bnstd_running = torch.ones(1, layer_count)


class Linear:
    def __init__(self, fan_in, fan_out, bias=True) -> None:
        self.weight = torch.randn(fan_in, fan_out, generator=g) / fan_in * 0.5
        self.bias = torch.zeros(fan_out) if bias == True else None

    def __call__(self, x):
        # input vector @ hidden_layer + bias
        self.out = x @ self.weight
        if self.bias != None:
            self.out += self.bias
        return self.out

    def parameters(self):
        return [self.weight, self.bias if self.bias != None else torch.tensor([])]


class BatchNorm1D:
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.training = True
        self.gamma = torch.zeros(dim)
        self.beta = torch.ones(dim)
        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)

    def __call__(self, x):
        if self.training:
            xmean = x.mean(0, keepdim=True)
            xvar = x.var(0, keepdim=True)
        else:
            xmean = self.running_mean
            xvar = self.running_var
            # ((h - bnmeani) / bnstdi)
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)
        self.out = self.gamma * xhat + self.beta
        if self.training:
            self.running_mean = (
                1 - self.momentum
            ) * self.running_mean + self.momentum * xmean
            self.running_var = (
                1 - self.momentum
            ) * self.running_var + self.momentum * xvar
        return self.out

    def parameters(self):
        return [self.gamma, self.beta]


class Tanh:
    def __call__(self, x):
        self.out = torch.tanh(x)
        return self.out

    def parameters(self):
        return []


layers = [
    Linear(no_of_vector_to_rep_char * block_size, layer_count),
    BatchNorm1D(layer_count),
    Tanh(),
    Linear(layer_count, layer_count),
    BatchNorm1D(layer_count),
    Tanh(),
    Linear(layer_count, layer_count),
    BatchNorm1D(layer_count),
    Tanh(),
    Linear(layer_count, layer_count),
    BatchNorm1D(layer_count),
    Tanh(),
    Linear(layer_count, vocab_size),
    BatchNorm1D(vocab_size),
]

with torch.no_grad():
    layers[-1].gamma *= 0.1
    # layers[-1].weight *= 0.1

    for layer in layers[:-1]:
        if isinstance(layer, Linear):
            layer.weight *= 5 / 3

parameters = [C] + [p for layer in layers for p in layer.parameters()]

total_parameter = sum(p.nelement() for p in parameters)
print(f"Total parameters: {total_parameter}")

for p in parameters:
    p.requires_grad = True
# print(emb)
# forward pass
# stats = {}
# lre = torch.linspace(-3, 0, 1000)
# learing_rate = 10**lre
iter = 1000
if not os.path.exists("model.pth"):
    mini_batch_size = 1000
    for i in range(iter):
        mini_batch = torch.randint(0, x_train.shape[0], (mini_batch_size,))
        emb = C[x_train[mini_batch]]
        x = emb.view(-1, no_of_vector_to_rep_char * block_size)
        for layer in layers:
            x = layer(x)
        loss = F.cross_entropy(x, y_train[mini_batch])

        # backward pass
        for p in parameters:
            p.grad = None
        loss.backward()
        rate = 0.1

        with torch.no_grad():
            for p in parameters:
                if p.grad is not None:
                    p -= rate * p.grad
        # stats[loss.item()] = rate.item()

    print(loss.item())

    @torch.no_grad()
    def evaluate_loss(input_dataset, output_dataset, type):
        emb = C[input_dataset]
        x = emb.view(-1, no_of_vector_to_rep_char * block_size)
        for layer in layers:
            x = layer(x)
        loss = F.cross_entropy(x, output_dataset)
        print(f"{type} loss: {loss.item()}")

    evaluate_loss(x_dev, y_dev, "Dev")
    evaluate_loss(x_test, y_test, "Test")


# before gain
# 2.1214377880096436
# Dev loss: 2.227320671081543
# Test loss: 2.217325210571289
# after gain
# 2.143170118331909
# Dev loss: 2.2153494358062744
# Test loss: 2.2046608924865723
