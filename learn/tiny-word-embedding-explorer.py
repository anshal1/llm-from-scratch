# NOTE - this file is for me to understand ow token IDs, embeddings, weight matrices, and matrix multiplication work, and to strenthen my knowledge.
import random
import re

import torch
import torch.nn.functional as F

g = torch.Generator().manual_seed(2004)
words = []
with open("./conversations.txt") as f:
    words = f.read()
    words = re.findall(r"\w+|\S", words)

words = list(set(words))
w_len = len(words)
print(w_len)
loss = torch.tensor(1/42597).float().log()
print(loss)


stoi = {s.replace("\n", " ").strip() :i for i, s in enumerate(words)}
itos = {i:s for s, i in stoi.items()}

inp = []
output = []

for i, _ in enumerate(words):
    if i >= w_len - 1:
        break
    else:
        inp.append(i)
        output.append(i+1)

inp = torch.tensor(inp)
output = torch.tensor(output)

print(f"{inp.shape=}")
print(f"{output.shape=}")

# print(stoi)
# print(itos)
embed_dim = 30
# every word will be represented by a 10 number vector
embedding_vector = torch.randn((w_len, embed_dim), generator=g)
# every word is represented by 10 number hence dim=0 = 10, dim=1 is upto us
hid_layer_dim_1 = 300
hidden_layer = torch.randn((embed_dim, hid_layer_dim_1))
bias = torch.randn(hid_layer_dim_1)

weight = torch.randn((hid_layer_dim_1, w_len),generator=g) * 0.01
bias_2 = torch.randn(w_len) * 0
parameter = [hidden_layer, bias, weight, bias_2, embedding_vector]
for p in parameter:
    p.requires_grad = True

print(sum(p.nelement() for p in parameter))
mini_batch_size = 50
def train(rate):
    for i in range(50000):
        mini_batch = torch.randint(0, inp.shape[0], (mini_batch_size,))
        emb = embedding_vector[inp[mini_batch]]
        h = emb @ hidden_layer + bias;
        h = F.relu(h)
        # print(h.shape)
        logits = h @ weight + bias_2
        # print(logits.shape)

        loss = F.cross_entropy(logits, output[mini_batch])
        print(loss.item())

        for p in parameter:
            p.grad = None
        loss.backward()

        with torch.no_grad():
            for p in parameter:
                if p.grad is not None:
                    p -= rate * p.grad

train(0.1)
train(0.01)
# word = input("Enter the word: ")
#
# word_id = stoi.get(word)
# if word_id == None:
#     print("word not found")
#     sys.exit(1)
#
# word_embed = embedding_vector[word_id]


# logits = word_embed @ weight
# prob_2 = logits.exp()             ---
# normalize = prob_2 / prob_2.sum() --- same as torch.softmax()
# print(normalize[:2])              ---
# prob = torch.softmax(logits, dim=0)
# sorted_probs = torch.argsort(prob, descending=True)
# print(f"Input word: {word}")
# print(f"Word token ID: {word_id}")
#
# print(f"Word token embedding: {word_embed.tolist()}")
#
# for i in sorted_probs[:10]:
#     print(f"{itos[int(i.item())]}: {prob[i].item():.4f}")


i_word = itos[random.randint(0, w_len - 1)]
sentence_len = 20


sentence = []
sentence.append(i_word)
word_id = stoi.get(i_word)

while True:
    with torch.no_grad():
        if word_id == None:
            break
        word_embed = embedding_vector[word_id]

        h = word_embed @ hidden_layer + bias
        h = F.relu(h)

        logits = h @ weight + bias_2

        prob = torch.softmax(logits, dim=0)

        ix = torch.multinomial(prob.float(), num_samples=1)
        sentence.append(itos[int(ix.item())])
        word_id = int(ix.item())
        if len(sentence) >= sentence_len:
            break
        # print(f"\nNext word predictions for: {i_word}")

print(" ".join(sentence))
