# NOTE - this file is for me to understand ow token IDs, embeddings, weight matrices, and matrix multiplication work, and to strenthen my knowledge.

import torch
import torch.nn.functional as F

# takes one word as input and returs the probability for all the next possible words
g = torch.Generator().manual_seed(2004)
words = []
with open("./sentences.txt") as f:
    words = f.read().split(" ")

words = list(set(words))
w_len = len(words)

stoi = {s.replace("\n", "") :i for i, s in enumerate(words)}
itos = {i:s for s, i in stoi.items()}

inp = []
output = []
# w_len - 1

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
embed_dim = 10
# every word will be represented by a 10 number vector
embedding_vector = torch.randn((w_len, embed_dim), generator=g)
# every word is represented by 10 number hence dim=0 = 10, dim=1 is upto us
hid_layer_dim_1 = 50
hidden_layer = torch.randn((embed_dim, hid_layer_dim_1))
bias = torch.randn(hid_layer_dim_1)

weight = torch.randn((hid_layer_dim_1, w_len),generator=g)
bias_2 = torch.randn(w_len)
parameter = [hidden_layer, bias, weight, bias_2, embedding_vector]
loss = torch.tensor([0])
for p in parameter:
    p.requires_grad = True
for i in range(1200):
    emb = embedding_vector[inp]
    h = emb @ hidden_layer + bias;
    h = F.relu(h)
    # print(h.shape)
    logits = h @ weight + bias_2
    # print(logits.shape)

    loss = F.cross_entropy(logits, output)
    # print(loss)

    for p in parameter:
        p.grad = None
    loss.backward()

    with torch.no_grad():
       for p in parameter:
           p -= 0.3 * p.grad

print(f"Loss: {loss.item()}")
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


i_word = input("Enter the word: ")
sentence_len = 20


sentence = []
sentence.append(i_word)
word_id = stoi.get(str(i_word))

while True:
    with torch.no_grad():
        if word_id == None:
            break
        word_embed = embedding_vector[word_id]

        h = word_embed @ hidden_layer + bias
        h = F.relu(h)

        logits = h @ weight + bias_2

        prob = torch.softmax(logits, dim=0)

        sorted_probs = torch.argsort(prob, descending=True)
        w = itos[int(sorted_probs[0].item())]
        sentence.append(w)
        word_id = stoi[w]
        if len(sentence) >= sentence_len:
            break
        # print(f"\nNext word predictions for: {i_word}")

print(" ".join(sentence))
