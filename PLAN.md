# Step by step plan (one weekend)

## Saturday morning: get it running (1 hour)
1. Install Python 3.10+ and run `pip install -r requirements.txt`.
2. `python data/download.py`, then `python src/train.py`. You should see the popularity baseline,
   then about 5 epochs, then test metrics close to the table in the README.
3. `python src/export_demo.py` and open `demo/index.html`. Click users, click a pin to see
   "More like this", switch to "Your saves" to see what the model learned from.

## Saturday afternoon: understand every file (2 to 3 hours)
Read in this order: `src/data.py`, `src/model.py`, `src/evaluate.py`, `src/train.py`.
For each one, write two sentences in your own words about what it does. Then try these and
note what happens to Recall@10:
* `--temperature 0.1` and `--temperature 0.02`
* `--dim 32` and `--dim 128`
* remove the logQ line in `model.py` (`logits = logits - log_q[...]`)

Add the best of these as an "Ablations" table in the README. Interviewers love seeing that you
tested your own design choices.

## Sunday: make it yours (3 to 4 hours)
Pick one:
* **Easier:** add a matrix factorisation baseline (one Embedding per side, no MLP) and compare.
* **Stronger for Pinterest:** add BPR loss as an alternative to in-batch softmax and compare.
  (Done: `python src/train.py --loss bpr`, see "Softmax vs BPR" in the README.)

Then push to GitHub as a public repo with the README screenshot, and pin it on your profile.

## Interview questions to practise
* **Why two towers and not one network that takes both IDs?** Pin vectors do not depend on the
  user, so they can be precomputed for millions of pins and searched with nearest neighbours in
  milliseconds.
* **What is logQ correction?** In-batch negatives are sampled in proportion to popularity, so
  popular pins get punished too often. Subtracting log of their frequency undoes that bias.
* **Why is Recall@10 only 6.5% when HR@10 is 86%?** HR@10 ranks the true pin against 99 random
  pins; Recall@10 ranks it against all 9,916. The second is much harder and closer to production.
  Both beat popularity by a wide margin.
* **How did you avoid overfitting to the test set?** A separate validation split chose the epoch;
  the test set was scored once.
* **Why did BPR lose to in-batch softmax?** Its uniformly sampled negatives are mostly obscure
  pins that are easy to beat, so the gradient vanishes early. In-batch negatives are popular pins,
  the real competition for the top 10, and there are 2,047 of them per step instead of 4.
* **What would you do next?** Add image embeddings to the pin tower for cold start, add a ranking
  stage, use FAISS at scale.
* **Why does it overfit after epoch 3?** Each pin has about 145 saves and each user about 26,
  so pure ID embeddings memorise quickly. Content features or weight decay would help.
