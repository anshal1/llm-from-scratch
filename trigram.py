import torch
import torch.nn.functional as F

inputs = []
targets = []
# name = "zamarrion"
# name = ".." + name + ".."
# free this name later to free up the memory
names = []

with open("names.txt") as f:
    while True:
        name = f.readline().replace("\n", "")
        if name == "":
            break
        names.append(name)

sorted_names = sorted(set("".join(names)))

stoi = {s: i + 1 for i, s in enumerate(sorted_names)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}

print(stoi)

inputs = []
targets = []
for n in names:
    name = ".." + n + ".."
    for i in range(len(name) - 2):
        inputs.append([stoi[name[i]], stoi[name[i + 1]]])
        targets.append(stoi[name[i + 2]])

names = None

inputs = torch.tensor(inputs)
targets = torch.tensor(targets)
num = inputs.nelement()

print(inputs.shape)
print(targets.shape)

Weight = torch.randn(54, 27, requires_grad=True)
print(f"{Weight.shape=}")

for i in range(1000):
    encoded_input = F.one_hot(inputs, num_classes=27).float()
    # print(f"{encoded_input.shape=}")
    encoded_input = encoded_input.flatten(start_dim=1)
    # print(f"{encoded_input.shape=}")
    logits = encoded_input @ Weight
    # print(f"{logits.shape=}")
    loss = F.cross_entropy(logits, targets)
    print(loss)
    Weight.grad = None
    loss.backward()

    Weight.data += -50 * Weight.grad


for i in range(10):
    out = []
    input = [0, 0]
    while True:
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
        input = [input[1], int(ix.item())]
        if ix == 0:
            break
    print("".join(out))
