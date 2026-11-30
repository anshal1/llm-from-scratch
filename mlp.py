import torch
import torch.nn.functional as F

with open("names.txt") as f:
    words = f.read().splitlines()

print(len(words))

chars = sorted(set("".join(words)))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}


# build the dataset

block_size = 3 # context length: how many characters do we take to predict the next one?
# X = input, Y = Output
X, Y = [], []
for w in words[:10]:

  #print(w)
  context = [0] * block_size
  for ch in w + '.':
    ix = stoi[ch]
    X.append(context)
    Y.append(ix)
    #print(''.join(itos[i] for i in context), '--->', itos[ix])
    context = context[1:] + [ix] # crop and append

X = torch.tensor(X)
Y = torch.tensor(Y)

print(X.shape)
print(Y.shape)

# lookup table C
C = torch.randn((27, 2))
layer_count = 100
# we have 3 input character and every input is represented by 2 vector so total of 6 vectors, 100 is upto us
# this is the hidden layer
emb = C[X]
print(emb.shape)
hidden_layer = torch.randn(6, layer_count)
bias = torch.randn(layer_count)
# this is the output layer
w2 = torch.randn((layer_count, 27))
b2 = torch.randn(27)
parameters = [hidden_layer, bias, w2, b2, C]

for p in parameters:
    p.requires_grad = True
# print(emb)
#
# forward pass
# lre = torch.linspace(-3, 0, 1000)
# lrs = 10**lre
# stats = {}
for i in range(1):
    h = torch.tanh(emb.view(-1, 6) @ hidden_layer + bias)
    print(f"{emb.view(-1, 6).shape=}")
    logits = h @ w2 + b2
    loss = F.cross_entropy(logits, Y)
    print(loss.item())

    # backward pass
    for p in parameters:
        p.grad = None
    loss.backward()
    # rate = lrs[i]
    for p in parameters:
        p.data += -0.1 * p.grad
    # stats[rate] = loss.item()
