# NOTE - this file is for me to understand ow token IDs, embeddings, weight matrices, and matrix multiplication work, and to strenthen my knowledge.
import sys

import torch

# takes one word as input and returs the probability for all the next possible words
g = torch.Generator().manual_seed(2004)
words = []
with open("./words.txt") as f:
    words = f.read().splitlines()

words = list(set(words))
words.sort()
w_len = len(words)

stoi = {s:i for i, s in enumerate(words)}
itos = {i:s for s, i in stoi.items()}

# print(stoi)
# print(itos)
embed_dim = 10
# every word will be represented by a 10 number vector
embedding_vector = torch.randn((w_len, embed_dim), generator=g)
print(embedding_vector.shape)


# 10 rows and 448 columns, every words has 10 number to represent itself
# and we need 10 row of number for all the words
weight = torch.randn((embed_dim, w_len),generator=g)


word = input("Enter the word: ")

word_id = stoi.get(word)
if word_id == None:
    print("word not found")
    sys.exit(1)

word_embed = embedding_vector[word_id]


logits = word_embed @ weight
# prob_2 = logits.exp()             ---
# normalize = prob_2 / prob_2.sum() --- same as torch.softmax()
# print(normalize[:2])              ---
prob = torch.softmax(logits, dim=0)
sorted_probs = torch.argsort(prob, descending=True)
print(f"Input word: {word}")
print(f"Word token ID: {word_id}")

print(f"Word token embedding: {word_embed.tolist()}")

for i in sorted_probs[:10]:
    print(f"{itos[int(i.item())]}: {prob[i].item():.4f}")
