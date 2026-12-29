"""Baseline GitHub : BiLSTM caractère par caractère du dépôt zzzDavid/ICDAR-2019-SROIE (task3, licence MIT).

Le modèle (MyModel0), l'étiquetage des caractères, le padding aléatoire et le décodage
(pred_to_dict) sont repris du dépôt d'origine. Seules différences :
  - entraîné et testé sur NOTRE split (500 train / 126 test), comme toutes les autres méthodes ;
  - testé aussi sur le texte produit par Tesseract (le dépôt ne teste que sur l'OCR annoté).
Hyperparamètres d'origine : 1500 itérations, batch 16, embedding 16, hidden 256.
"""
import json
import random
import sys
from pathlib import Path
from string import ascii_uppercase, digits, punctuation

import numpy
import regex
import torch
from torch import nn, optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import CACHE, DATA, RESULTS, load_label, split_keys  # noqa: E402
from src.evaluate import score  # noqa: E402

VOCAB = ascii_uppercase + digits + punctuation + " \t\n"
FIELDS = ["company", "date", "address", "total"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU Colab conseillé (~3 h sur CPU)
torch.manual_seed(0)
random.seed(0)


class MyModel0(nn.Module):  # repris tel quel du dépôt
    def __init__(self, vocab_size, embed_size, hidden_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers=2, bidirectional=True)
        self.linear = nn.Linear(hidden_size * 2, 5)

    def forward(self, inpt):
        feature, _ = self.lstm(self.embed(inpt))
        return self.linear(feature)


def clean(text):
    text = text.upper()
    return "".join(c if c in VOCAB else " " for c in text)


def doc_text(doc):
    """Équivalent de sort_text() du dépôt : lignes séparées par \\n."""
    return clean("\n".join(l["text"] for l in doc["lines"]))


def label_text(text, key_info):
    """Étiquetage caractère par caractère (logique de create_data() du dépôt)."""
    text_space = regex.sub(r"[\t\n]", " ", text)
    text_class = numpy.zeros(len(text), dtype=int)
    for i, k in enumerate(FIELDS):
        v = clean(key_info[k])
        if not v:
            continue
        try:
            if k == "total":
                ve = regex.escape(v)
                s = (regex.search(r"(\bTOTAL[^C]*ROUND[^C]*)(" + ve + r")(\b)", text_space)
                     or regex.search(r"(\bTOTAL[^C]*)(" + ve + r")(\b)", text_space)
                     or regex.search(r"(\b)(" + ve + r")(\b)", text_space)
                     or regex.search(r"()(" + ve + r")()", text_space))
                if s is None:
                    continue
                text_class[range(*s.span(2))] = i + 1
            else:
                if v not in text_space:
                    s, e = None, 0
                    while s is None and e < 3:
                        e += 1
                        s = regex.search(r"(\b" + regex.escape(v) + r"\b){e<=" + str(e) + r"}", text_space)
                    if s is None:
                        continue
                    v = s[0]
                pos = text_space.find(v)
                text_class[pos: pos + len(v)] = i + 1
        except regex.error:
            continue
    return text_class


def random_string(n):
    if n == 0:
        return ""
    x = random.random()
    if x > 0.5:
        return " " * n
    if x > 0.3:
        return "".join(random.choices(digits + " \t\n", k=n))
    if x > 0.2:
        return "".join(random.choices(ascii_uppercase + " \t\n", k=n))
    if x > 0.1:
        return "".join(random.choices(ascii_uppercase + digits + " \t\n", k=n))
    return "".join(random.choices(ascii_uppercase + digits + punctuation + " \t\n", k=n))


def batch(data, keys, bs):
    ks = random.sample(keys, bs)
    texts = [data[k][0] for k in ks]
    labels = [data[k][1] for k in ks]
    maxlen = max(len(t) for t in texts)
    for i, t in enumerate(texts):  # robust_padding du dépôt
        if len(t) < maxlen:
            pb = random.randint(0, maxlen - len(t))
            pa = maxlen - pb - len(t)
            texts[i] = random_string(pb) + t + random_string(pa)
            labels[i] = numpy.pad(labels[i], (pb, pa), "constant", constant_values=0)
    x = torch.tensor([[VOCAB.find(c) for c in t] for t in texts], dtype=torch.long).T
    y = torch.tensor(numpy.stack(labels), dtype=torch.long).T
    return x, y


def pred_to_dict(text, pred, prob):  # repris du dépôt
    res = {k: ("", 0) for k in FIELDS}
    seps = [0] + (numpy.nonzero(numpy.diff(pred))[0] + 1).tolist() + [len(pred)]
    for i in range(len(seps) - 1):
        c = pred[seps[i]] - 1
        if c == -1:
            continue
        p = prob[seps[i]: seps[i + 1]].max()
        if p > res[FIELDS[c]][1]:
            res[FIELDS[c]] = (text[seps[i]: seps[i + 1]], p)
    return {k: regex.sub(r"[\t\n]", " ", v[0].strip()) for k, v in res.items()}


def predict(model, text):
    if not text.strip():
        return {k: "" for k in FIELDS}
    x = torch.tensor([VOCAB.find(c) for c in text], dtype=torch.long)[:, None].to(DEVICE)
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=2)
    prob, pred = prob.max(dim=2)
    return pred_to_dict(text, pred.squeeze(1).cpu().numpy(), prob.squeeze(1).cpu().numpy())


if __name__ == "__main__":
    torch.set_num_threads(4)
    print("device :", DEVICE, flush=True)
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    train, test = split_keys()
    data = {}
    for k in train:
        t = doc_text(json.loads((CACHE / "gt" / f"{k}.json").read_text()))
        data[k] = (t, label_text(t, load_label(k)))
    model = MyModel0(len(VOCAB), 16, 256).to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([0.1, 1, 1.2, 0.8, 1.5], device=DEVICE))
    opt = optim.Adam(model.parameters())
    sched = optim.lr_scheduler.StepLR(opt, 1000)
    model.train()
    for it in range(1, iters + 1):
        x, y = batch(data, train, 16)
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        loss = crit(model(x).view(-1, 5), y.reshape(-1))
        loss.backward()
        opt.step()
        sched.step()
        if it % 50 == 0:
            print(f"iter {it} loss {loss.item():.4f}", flush=True)
    torch.save(model.state_dict(), Path(__file__).parent / "bilstm_model.pth")
    model.eval()
    for src in ["gt", "tesseract"]:
        preds = {k: predict(model, doc_text(json.loads((CACHE / src / f"{k}.json").read_text()))) for k in test}
        df = score(preds, test)
        print(f"== BiLSTM GitHub | OCR = {src}\n{df}\n", flush=True)
        df.to_csv(RESULTS / f"scores_bilstm_{src}.csv")
        (RESULTS / f"preds_bilstm_{src}.json").write_text(json.dumps(preds, indent=1, ensure_ascii=False))
