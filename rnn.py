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

if os.path.exists("model.pth"):
    checkpoint = torch.load("model.pth", weights_only=True)
    C = checkpoint["embedding_layer"]
    hidden_layer = checkpoint["hidden_layer"]
    bias = checkpoint["bias"]
    b2 = checkpoint["bias_2"]
    w2 = checkpoint["weight"]
    batch_normalization_gain = checkpoint["batch_normalization_gain"]
    batch_bias = checkpoint["batch_bias"]
else:
    # lookup table C
    C = torch.randn((27, no_of_vector_to_rep_char), generator=g)
    # we have 3 input character and every input is represented by 2 vector so total of 6 vectors, 100 is upto us
    # this is the hidden layer
    hidden_layer = (
        torch.randn(no_of_vector_to_rep_char * block_size, layer_count, generator=g)
        * (5 / 3)
        / (no_of_vector_to_rep_char * block_size) ** 0.5
    )
    # bias is not needed when doing batch normalization
    bias = torch.randn(layer_count, generator=g) * 0.01
    # this is the output layer
    # making the weight close to zero during initialization
    w2 = torch.randn((layer_count, 27), generator=g) * 0.01
    # making the bias to 0 during initialization
    b2 = torch.randn(27, generator=g) * 0
    batch_normalization_gain = torch.ones(1, layer_count)
    batch_bias = torch.zeros(1, layer_count)

bnmean_running = torch.zeros(1, layer_count)
bnstd_running = torch.ones(1, layer_count)


parameters = [hidden_layer, bias, w2, b2, C, batch_bias, batch_normalization_gain]

total_parameter = sum(p.nelement() for p in parameters)
print(f"Total parameters: {total_parameter}")

for p in parameters:
    p.requires_grad = True
# print(emb)
# forward pass
# stats = {}
# lre = torch.linspace(-3, 0, 1000)
# learing_rate = 10**lre
iter = 50000
if not os.path.exists("model.pth"):
    mini_batch_size = 1000
    for i in range(iter):
        mini_batch = torch.randint(0, x_train.shape[0], (mini_batch_size,))
        emb = C[x_train[mini_batch]]
        embView = emb.view(-1, no_of_vector_to_rep_char * block_size)
        h = embView @ hidden_layer
        # batch normalization
        bnmeani = h.mean(dim=0, keepdim=True)
        bnstdi = h.std(0, keepdim=True)
        # add a small number to bnstdi incase the value is zero, to avoid dividing by zero
        h = batch_normalization_gain * ((h - bnmeani) / bnstdi) + batch_bias
        h = torch.tanh(h)

        with torch.no_grad():
            bnmean_running = 0.999 * bnmean_running + 0.001 + bnmeani
            bnstd_running = 0.999 * bnstd_running + 0.001 + bnstdi
        # print(f"{emb.view(-1, 6).shape=}")
        logits = h @ w2 + b2
        loss = F.cross_entropy(logits, y_train[mini_batch])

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
        embView = emb.view(-1, no_of_vector_to_rep_char * block_size)
        h = embView @ hidden_layer
        # batch normalization
        h = (
            batch_normalization_gain * ((h - bnmean_running) / bnstd_running)
            + batch_bias
        )
        h = torch.tanh(h)
        # print(f"{emb.view(-1, 6).shape=}")
        logits = h @ w2 + b2
        loss = F.cross_entropy(logits, output_dataset)
        print(f"{type} loss: {loss.item()}")

    evaluate_loss(x_dev, y_dev, "Dev")
    evaluate_loss(x_test, y_test, "Test")

    torch.save(
        {
            "embedding_layer": C,
            "hidden_layer": hidden_layer,
            "weight": w2,
            "bias_2": b2,
            "bias": bias,
            "batch_normalization_gain": batch_normalization_gain,
            "batch_bias": batch_bias,
        },
        "model.pth",
    )
max_tokens = 8
# predict names
for i in range(20):
    out = []
    context = [0] * block_size
    while True:
        emb = C[torch.tensor(context)]
        embView = emb.view(-1, no_of_vector_to_rep_char * block_size)
        h = embView @ hidden_layer
        h = torch.tanh(h)
        logits = h @ w2 + b2
        probs = torch.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0 or len(out) >= max_tokens:
            break
    print("".join(itos[i] for i in out))


# before gain
# 2.1214377880096436
# Dev loss: 2.227320671081543
# Test loss: 2.217325210571289
# after gain
# 2.143170118331909
# Dev loss: 2.2153494358062744
# Test loss: 2.2046608924865723
