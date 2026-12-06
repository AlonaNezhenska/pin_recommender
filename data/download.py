"""Download the Pinterest-20 interaction dataset (He et al., Neural Collaborative Filtering, WWW 2017).

55,187 users, 9,916 pins, ~1.5M "user pinned image to a board" interactions.
Each user has exactly one held out test pin plus 99 sampled negative pins.
"""
import pathlib
import urllib.request

BASE = "https://raw.githubusercontent.com/hexiangnan/neural_collaborative_filtering/master/Data/"
FILES = ["pinterest-20.train.rating", "pinterest-20.test.rating", "pinterest-20.test.negative"]

out = pathlib.Path(__file__).parent
for name in FILES:
    path = out / name
    if path.exists():
        print("already have", name)
        continue
    print("downloading", name)
    urllib.request.urlretrieve(BASE + name, path)
print("done")
