# Two-tower pin recommender in PyTorch

A retrieval model that learns which pins a user will save next, trained on real Pinterest
interaction data, with a masonry grid demo to browse the recommendations. Two training losses
are implemented and compared: in-batch sampled softmax with logQ correction, and BPR.

![The demo's "For you" feed: the held out pin is found at rank 1](demo/screenshot.png)

## Results

Dataset: **Pinterest-20** (He et al., *Neural Collaborative Filtering*, WWW 2017).
55,187 users, 9,916 pins, 1,445,622 saves. For each user one save is held out for testing.

| Model | Recall@10 (all 9,916 pins) | HR@10 (1 vs 99 negatives) | NDCG@10 |
|---|---|---|---|
| Most popular pins | 0.7% | 27.5% | 0.141 |
| Two-tower, BPR loss | 4.0% | 83.0% | 0.499 |
| **Two-tower, in-batch softmax + logQ** | **6.5%** | **85.9%** | **0.547** |

![Test metrics for the popularity baseline, softmax and BPR](results/test_metrics.svg)

* Recall@10 over the full catalogue is **9x the popularity baseline**.
* HR@10 of 85.9% is in the same range as the NCF paper's best model on this dataset (about 88%),
  from a simpler model whose pin vectors can be precomputed and searched at scale.
* The popularity baseline matches the paper's ItemPop number (27.3%), a sanity check that the
  evaluation is set up correctly.
* Training takes about 30 to 45 seconds per epoch on a laptop CPU. Early stopping on a validation
  split picked epoch 3 (softmax) and epoch 5 (BPR). Full numbers per epoch are in
  `results/metrics.json` and `results/metrics_bpr.json`.

## Softmax vs BPR: which loss trains a better retriever?

Same towers, same data, same early stopping, only the loss changes.

| | In-batch softmax + logQ | BPR (Rendle et al., 2009) |
|---|---|---|
| Negatives | the other 2,047 pins in the batch | 4 pins drawn uniformly from the catalogue |
| Which pins are negatives | popular ones, in proportion to their saves | mostly obscure ones |
| Loss | cross entropy over the whole batch | −log σ(s_pos − s_neg), averaged |
| Popularity correction | subtract log(pin frequency) | none needed, sampling is already uniform |
| Best epoch | 3 | 5 |
| **Test Recall@10** | **6.5%** | 4.0% |

![Validation Recall@10 per epoch for both losses](results/val_curve.svg)

**Softmax wins by about 60% on full catalogue Recall@10**, while the gap on the easier
1 vs 99 protocol is only 3 points. Why:

* **Uniform negatives are too easy.** Most of the 9,916 pins are rarely saved, so a random
  negative is usually a pin nobody would confuse with the positive. BPR's training loss drops to
  0.06 within a few epochs: the model is already beating those negatives and gets almost no
  gradient. In-batch negatives are popular pins, which are exactly the ones competing for the top
  10 at serving time.
* **Many negatives per step beat a few.** Softmax compares each positive with 2,047 pins at
  once; BPR with 4. The more negatives, the closer the training objective is to the real task of
  ranking the whole catalogue.
* **The sampled metric hides this.** HR@10 draws its 99 negatives uniformly too, the same
  easy kind BPR trains on, so BPR looks nearly as good there. Recall@10 against every pin
  exposes the difference. It is a good reminder to evaluate retrieval on the full catalogue.

Natural follow ups: BPR with popularity sampled or in-batch negatives, or hard negative mining
from the model's own top 100.

## How it works

```
 user id ──► Embedding(64) ──► residual MLP ──► L2 normalise ──► u ─┐
                                                                    ├─► score = u · v / τ
 pin id  ──► Embedding(64) ──► residual MLP ──► L2 normalise ──► v ─┘
```

* **Two towers.** Users and pins are encoded separately, so all pin vectors can be computed once
  and put in a nearest neighbour index. Serving a user is then one vector lookup plus an
  approximate nearest neighbour search, which is how candidate generation works in production
  recommenders.
* **In-batch negatives.** For a batch of 2,048 (user, saved pin) pairs, every other pin in the
  batch is a negative. The loss is softmax cross entropy over the batch, temperature τ = 0.05.
* **logQ correction.** Popular pins appear as negatives far more often than rare ones, which
  would push their scores down unfairly. Subtracting log(pin frequency) from each logit corrects
  that sampling bias (Yi et al., RecSys 2019).
* **Duplicate masking.** If the same pin appears twice in a batch, its copy is not counted as a
  negative.
* **Early stopping.** One random save per user is moved from training to a validation set; the
  epoch with the best validation Recall@10 is kept, so the test set is used only once.
* **BPR alternative.** `--loss bpr` swaps the loss for Bayesian Personalised Ranking with
  `--neg` uniformly sampled negatives per positive (default 4), keeping everything else the same.
* **More like this.** In the demo, clicking a pin shows its nearest neighbours in the pin tower's
  embedding space.

## The demo

`demo/index.html` is a single file with no build step and no server. Pick a user, browse their
recommendations, switch between the softmax and BPR models in the top right, open **Your saves** to
see the history the model learned from, or open **Compare models** to see both top 10s side by side.

**Compare models**: the same user's top 10 from each loss. Pins both models picked are marked
*In both*, and the green badge marks the held out pin the user really saved next.

![Compare models view: softmax and BPR top 10 side by side](docs/compare.png)

**More like this**: clicking any pin shows its nearest neighbours in the pin tower's embedding
space, the same lookup a production system would do with an approximate nearest neighbour index.

![More like this: nearest neighbours of a pin](docs/similar.png)

Every view is stored in the URL, so you can link straight to it, for example
`demo/index.html#user=4719&tab=compare` or `demo/index.html#model=bpr&pin=5559`.

## Run it

```bash
pip install -r requirements.txt
python data/download.py        # about 20 MB
python src/train.py            # in-batch softmax, writes results/metrics.json
python src/train.py --loss bpr # BPR, writes results/metrics_bpr.json
python src/export_demo.py      # writes demo/data.js with both models
python src/plot_results.py     # redraws the charts in results/
open demo/index.html           # or double click it
```

## Project layout

```
data/download.py     fetches Pinterest-20
src/data.py          loads the data, PyTorch Dataset
src/model.py         two-tower model, in-batch loss with logQ correction, BPR loss
src/evaluate.py      HR@10, NDCG@10 (sampled) and Recall@10 (full catalogue)
src/train.py         training loop (--loss softmax|bpr), early stopping, popularity baseline
src/export_demo.py   recommendations and similar pins from every trained model, for the demo
src/plot_results.py  draws the README charts as SVG, no plotting library needed
demo/index.html      masonry grid demo (no build step, no server)
docs/                demo screenshots
```

## Limitations and next steps

* Pinterest-20 has pin IDs but no images or text, so the demo shows placeholder photos seeded by
  pin ID. The natural next step is adding image features (for example a pretrained ResNet or CLIP
  embedding) to the pin tower, which also solves cold start for brand new pins.
* Add a ranking stage on top of retrieval (a small model that rescores the top 100 with richer
  features).
* Replace the brute force search with FAISS for a catalogue of millions of pins.
