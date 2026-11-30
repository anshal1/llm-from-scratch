import torch
import torch.nn.functional as F
import random
import os

with open("names.txt") as f:
    words = f.read().splitlines()
w_len = len(words)
print(w_len)

chars = sorted(set("".join(words)))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}



block_size = 3 # context length: how many characters do we take to predict the next one?
def build_dataset(words):
    # build the dataset
    # X = input, Y = Output
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            #print(''.join(itos[i] for i in context), '--->', itos[ix])
            context = context[1:] + [ix] # crop and append

    X = torch.tensor(X)
    Y = torch.tensor(Y)
    return X,Y
    print(X.shape)
    print(Y.shape)

random.seed(20004)
random.shuffle(words)
n1 = int(0.8 * w_len)
n2 = int(0.9 * w_len)
# training data set
x_train, y_train = build_dataset(words[:n1])
x_dev, y_dev =build_dataset(words[n1:n2])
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
else:
    # lookup table C
    C = torch.randn((27, no_of_vector_to_rep_char), generator=g)
    # we have 3 input character and every input is represented by 2 vector so total of 6 vectors, 100 is upto us
    # this is the hidden layer
    hidden_layer = torch.randn(no_of_vector_to_rep_char * block_size, layer_count, generator=g)
    bias = torch.randn(layer_count, generator=g)
    # this is the output layer
    w2 = torch.randn((layer_count, 27), generator=g)
    b2 = torch.randn(27, generator=g)
parameters = [hidden_layer, bias, w2, b2, C]

total_parameter = sum(p.nelement() for p in parameters)
print(f"Total parameters: {total_parameter}")

for p in parameters:
    p.requires_grad = True
# print(emb)
# forward pass
# stats = {}
# lre = torch.linspace(-3, 0, 1000)
# learing_rate = 10**lre
if not os.path.exists("model.pth"):
    mini_batch_size = 1000
    for i in range(100000):
        if i % 1000 == 0:
            print(f"{i} steps completed during training")
        mini_batch = torch.randint(0, x_train.shape[0], (mini_batch_size,))
        emb = C[x_train[mini_batch]]
        h = torch.tanh(emb.view(-1, no_of_vector_to_rep_char * block_size) @ hidden_layer + bias)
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

    # keys = sorted(stats.keys())
    # print(stats[keys[0]]) # 0.1645
    # learning rate decay
    for i in range(50000):
        if i % 1000 == 0:
            print(f"{i} steps completed during learning decay")
        mini_batch = torch.randint(0, x_train.shape[0], (mini_batch_size,))
        emb = C[x_train[mini_batch]]
        h = torch.tanh(emb.view(-1, no_of_vector_to_rep_char * block_size) @ hidden_layer + bias)
        # print(f"{emb.view(-1, 6).shape=}")
        logits = h @ w2 + b2
        loss = F.cross_entropy(logits, y_train[mini_batch])

        # backward pass
        for p in parameters:
            p.grad = None
        loss.backward()
        rate = 0.01

        with torch.no_grad():
            for p in parameters:
                if p.grad is not None:
                    p -= rate * p.grad
        # stats[loss.item()] = rate.item()

    print(loss.item())

    def evaluate_loss(input_dataset, output_dataset, type):
        emb = C[input_dataset]
        h = torch.tanh(emb.view(-1, no_of_vector_to_rep_char * block_size) @ hidden_layer + bias)
        # print(f"{emb.view(-1, 6).shape=}")
        logits = h @ w2 + b2
        loss = F.cross_entropy(logits, output_dataset)
        print(f"{type} loss: {loss.item()}")

    evaluate_loss(x_dev, y_dev, "Dev")
    evaluate_loss(x_test, y_test, "Test")

    torch.save({
        "embedding_layer":C,
        "hidden_layer":hidden_layer,
        "weight":w2,
        "bias_2":b2,
        "bias":bias
    }, "model.pth")

# predict names
for i in range(20):
    out = []
    context = [0] * block_size
    while True:
        emb = C[torch.tensor(context)]
        h = torch.tanh(emb.view(-1, no_of_vector_to_rep_char * block_size) @ hidden_layer + bias)
        logits = h @ w2 + b2
        probs = torch.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0:
            break
    print("".join(itos[i] for i in out))