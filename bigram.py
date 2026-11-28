import torch
import torch.nn.functional as F

with open("names.txt") as f:
    names = f.read().splitlines()

print(len(names))

chars = sorted(set("".join(names)))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}

# print(stoi)
# print(itos)

# N = torch.zeros(27, 27, dtype=torch.int32)
#
# for name in names:
#     chs = ["."] + list(name) + ["."]
#     for ch1, ch2 in zip(chs, chs[1:]):
#         ix1 = stoi[ch1]
#         ix2 = stoi[ch2]
#         N[ix1, ix2] += 1
#
#
g = torch.Generator().manual_seed(2147483647)
# adding to make sure there are no zero values in the dataset to avoid getting infinity loss
# P = (N + 1).float()
# P /= P.sum(1, keepdim=True)
# print(P.shape)
#
# for i in range(10):
#     out = []
#     idx = 0
#     while True:
#         if idx >= 27:
#             idx = 0
#         ix = torch.multinomial(
#             P[idx], num_samples=1, replacement=True, generator=g
#         ).item()
#         out.append(itos[int(ix)])
#         if ix == 0:
#             break
#         idx += 1
#     print("".join(out))
#
# log_likelihood = 0.0
# n = 0
# for name in names:
#     chs = ["."] + list(name) + ["."]
#     for ch1, ch2 in zip(chs, chs[1:]):
#         ix1 = stoi[ch1]
#         ix2 = stoi[ch2]
#         prob = P[ix1, ix2]
#         log_likelihood += torch.log(prob)
#         n += 1
# print(f"{ch1}{ch2} Prob: {prob}")

# when closer to 0 our predication are good, the higher the value the more bad predication gets
# negative_log_likelihook = -log_likelihood
# normalized = negative_log_likelihook / n
# print(normalized)

inputs, targets = [], []
for name in names:
    chs = ["."] + list(name) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        inputs.append(ix1)
        targets.append(ix2)

inputs = torch.tensor(inputs)
targets = torch.tensor(targets)
num = inputs.nelement()

# print(inputs.shape)


Weight = torch.randn(27, 27, requires_grad=True, generator=g)
# Weight[0] represent the . character according to itos
# Weight[0] will have 27 entries representing the probability for all the 27 character (including .), i.e when the idx = 0 we check which character has the high probability to become the next character, and when we find one we use the index of that probability to get the character from itos
# print(f"{Weight.shape=}")

# for i in range(100):
#     inputs_encoded = F.one_hot(inputs, num_classes=27).float()
#     # print(f"{inputs_encoded=}, {inputs_encoded.shape}")
#     logits = inputs_encoded @ Weight
#     # print(f"{logits=} {logits.shape}")
#     counts = logits.exp()
#     probs = counts / counts.sum(1, keepdim=True)
#     loss = -probs[torch.arange(num), inputs[0]].log().mean() + 0.1 * (Weight**2).mean()
#     print(loss.item())
#     Weight.grad = None
#     loss.backward()
#     Weight.data += -8 * Weight.grad
#
for i in range(10):
    inputs_encoded = F.one_hot(inputs, num_classes=27).float()

    logits = inputs_encoded @ Weight

    loss = F.cross_entropy(logits, targets)
    print(loss)
    Weight.grad = None
    loss.backward()

    Weight.data += -50 * Weight.grad

# with open("weight.txt", "w") as f:
#     f.write(f"{Weight.item()}")

for i in range(10):
    out = []
    input = 0
    while True:
        # for . it will return [1, 0,0,0....0] len = 27, the 0th element is 1 cause the index for . is 0
        inputs_encoded = F.one_hot(torch.tensor([input]), num_classes=27).float()
        inputs_encoded = inputs_encoded.flatten(start_dim=1)
        # print(f"{inputs_encoded.shape=}")
        # this will return a array of all the probabilities of the next character for the current input
        logits = inputs_encoded @ Weight
        # print(f"{logits.shape=}")
        # because some values can be negative
        counts = logits.exp()
        # print(f"{counts.shape=}")
        probs = counts / counts.sum(1, keepdim=True)
        # print(f"{probs.shape=}")
        ix = torch.multinomial(probs[0], num_samples=1)
        out.append(itos[int(ix)])
        input = int(ix.item())
        if ix == 0:
            break

    print("".join(out))
