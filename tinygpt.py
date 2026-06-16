import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_blocks import Block

print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

# LOAD CORPUS

with open(
    "corpus.txt",
    "r",
    encoding="utf-8"
) as f:

    text = f.read()


# ==================================================
# TOKENIZERS
# ==================================================

class CharacterTokenizer:

    def __init__(self, text):

        self.vocab = sorted(list(set(text)))

        self.stoi = {
            ch:i
            for i,ch in enumerate(self.vocab)
        }

        self.itos = {
            i:ch
            for i,ch in enumerate(self.vocab)
        }

    def encode(self, text):

        return [
            self.stoi[c]
            for c in text
        ]

    def decode(self, ids):

        return ''.join(
            self.itos[i]
            for i in ids
        )

    @property
    def vocab_size(self):

        return len(self.vocab)


class WordTokenizer:

    def __init__(self, text):

        self.vocab = sorted(
            list(set(text.split()))
        )

        self.stoi = {
            w:i
            for i,w in enumerate(self.vocab)
        }

        self.itos = {
            i:w
            for i,w in enumerate(self.vocab)
        }

    def encode(self, text):

        return [
            self.stoi[w]
            for w in text.split()
            if w in self.stoi
        ]

    def decode(self, ids):

        return ' '.join(
            self.itos[i]
            for i in ids
        )

    @property
    def vocab_size(self):

        return len(self.vocab)


class SubwordTokenizer:

    def __init__(self, text):

        subwords = []

        for word in text.split():

            if len(word) <= 3:

                subwords.append(word)

            else:

                for i in range(
                    0,
                    len(word),
                    3
                ):
                    subwords.append(
                        word[i:i+3]
                    )

        self.vocab = sorted(
            list(set(subwords))
        )

        self.stoi = {
            s:i
            for i,s in enumerate(self.vocab)
        }

        self.itos = {
            i:s
            for i,s in enumerate(self.vocab)
        }

    def encode(self, text):

        result = []

        for word in text.split():

            if len(word) <= 3:

                if word in self.stoi:

                    result.append(
                        self.stoi[word]
                    )

            else:

                for i in range(
                    0,
                    len(word),
                    3
                ):

                    piece = word[i:i+3]

                    if piece in self.stoi:

                        result.append(
                            self.stoi[piece]
                        )

        return result

    def decode(self, ids):

        return ' '.join(
            self.itos[i]
            for i in ids
        )

    @property
    def vocab_size(self):

        return len(self.vocab)


# ==================================================
# PILIH TOKENIZER
# ==================================================

TOKENIZER_TYPE = "char"
# TOKENIZER_TYPE = "word"
# TOKENIZER_TYPE = "subword"

if TOKENIZER_TYPE == "char":

    tokenizer = CharacterTokenizer(text)

elif TOKENIZER_TYPE == "word":

    tokenizer = WordTokenizer(text)

elif TOKENIZER_TYPE == "subword":

    tokenizer = SubwordTokenizer(text)

else:

    raise ValueError(
        "Tokenizer tidak valid"
    )

print("\n====================")
print("TOKENIZER")
print("====================")

print("Type :", TOKENIZER_TYPE)
print("Vocabulary :", tokenizer.vocab_size)

print("\nSample Vocabulary:")
print(tokenizer.vocab[:30])

ids = tokenizer.encode(text)

data = torch.tensor(
    ids,
    dtype=torch.long
)

vocab_size = tokenizer.vocab_size

print("Vocabulary:", vocab_size)

# TRAIN / TEST SPLIT

n = int(0.9 * len(data))

train_data = data[:n]
test_data = data[n:]

# HYPERPARAMETER


block_size = 32
embedding_dim = 128

n_heads = 4
n_layers = 4

epochs = 5000
lr = 1e-3

# BATCH

def get_batch(
    split="train",
    batch_size=16
):

    source = (
        train_data
        if split == "train"
        else test_data
    )

    ix = torch.randint(
        len(source)-block_size,
        (batch_size,)
    )

    x = torch.stack([
        source[i:i+block_size]
        for i in ix
    ])

    y = torch.stack([
        source[i+1:i+block_size+1]
        for i in ix
    ])

    return x, y


# MODEL

class TinyGPT(nn.Module):

    def __init__(self):

        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.position_embedding = nn.Embedding(
            block_size,
            embedding_dim
        )

        self.blocks = nn.Sequential(
            *[
                Block(
                    embedding_dim,
                    block_size,
                    n_heads
                )
                for _ in range(n_layers)
            ]
        )

        self.ln_f = nn.LayerNorm(
            embedding_dim
        )

        self.head = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(
        self,
        idx,
        targets=None
    ):

        B,T = idx.shape

        tok_emb = self.token_embedding(
            idx
        )

        pos_emb = self.position_embedding(
            torch.arange(T)
        )

        x = tok_emb + pos_emb

        x = self.blocks(x)

        x = self.ln_f(x)

        logits = self.head(x)

        loss = None

        if targets is not None:

            B,T,C = logits.shape

            loss = F.cross_entropy(
                logits.view(B*T,C),
                targets.view(B*T)
            )

        return logits, loss

    def generate(
        self,
        idx,
        max_new_tokens
    ):

        for _ in range(max_new_tokens):

            idx_cond = idx[:, -block_size:]

            logits,_ = self(idx_cond)

            logits = logits[:, -1, :]

            probs = F.softmax(
                logits,
                dim=-1
            )

            next_idx = torch.multinomial(
                probs,
                1
            )

            idx = torch.cat(
                (
                    idx,
                    next_idx
                ),
                dim=1
            )

        return idx

# ACCURACY

@torch.no_grad()
def evaluate():

    model.eval()

    xb,yb = get_batch(
        "test",
        64
    )

    logits, loss = model(
        xb,
        yb
    )

    preds = torch.argmax(
        logits,
        dim=-1
    )

    acc = (
        (preds == yb)
        .float()
        .mean()
        .item()
    )

    model.train()

    return loss.item(), acc

# TRAINING

model = TinyGPT()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=lr
)

for step in range(epochs):

    xb,yb = get_batch()

    logits,loss = model(
        xb,
        yb
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if step % 300 == 0:

        val_loss,val_acc = evaluate()

        print(
            f"Step {step} | "
            f"Loss={val_loss:.4f} | "
            f"Accuracy={val_acc*100:.2f}%"
        )

# FINAL RESULT

loss,acc = evaluate()

print("\nFINAL RESULT")
print("Loss :", loss)
print("Accuracy :", acc*100)

# GENERATE

sample_prompt = text[:20]

context = torch.tensor(
    [tokenizer.encode(sample_prompt)],
    dtype=torch.long
)
# generate new tokens from the model
model.eval()
with torch.no_grad():
    out = model.generate(
        context,
        max_new_tokens=100
    )

print(tokenizer.decode(out[0].tolist()))