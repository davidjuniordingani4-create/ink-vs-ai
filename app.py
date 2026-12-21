"""Ink vs AI. Train locally on the scikit-learn digits dataset."""

import json
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from functools import lru_cache
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix


@lru_cache(maxsize=1)
def train():
    x, y = load_digits(return_X_y=True)
    train_x, test_x, train_y, test_y = train_test_split(
        x, y, stratify=y, test_size=0.2, random_state=42
    )
    model = KNeighborsClassifier(
        n_neighbors=7, weights="distance", algorithm="kd_tree"
    ).fit(train_x, train_y)
    pred = model.predict(test_x)
    report = dict(
        correct=int((pred == test_y).sum()),
        total=len(test_y),
        matrix=confusion_matrix(test_y, pred).tolist(),
    )
    return model, train_x, train_y, report


def normalize(image):
    """Fit the ink bounds to a centred 8x8 cell grid, preserving aspect ratio."""
    ink = np.asarray(image, dtype=float)
    if (
        ink.shape != (64, 64)
        or not np.isfinite(ink).all()
        or ink.min() < 0
        or ink.max() > 1
    ):
        raise ValueError("Expected a 64 by 64 alpha mask")
    y, x = np.where(ink > 0.1)
    if len(x) < 12 or np.ptp(y) < 6:
        raise ValueError("Draw a larger digit")
    patch = ink[y.min() : y.max() + 1, x.min() : x.max() + 1]
    h, w = patch.shape
    scale = min(62 / h, 54 / w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = patch[np.arange(nh)[:, None] * h // nh, np.arange(nw) * w // nw]
    grid = np.zeros((64, 64))
    top, left = (64 - nh) // 2, (64 - nw) // 2
    grid[top : top + nh, left : left + nw] = resized
    return grid.reshape(8, 8, 8, 8).mean(axis=(1, 3)).reshape(1, 64) * 16


def play(data):
    model, x, y, report = train()
    if data == {"report": True}:
        return report
    sample = normalize(data["ink"])
    votes = model.predict_proba(sample)[0]
    indices = model.kneighbors(sample, n_neighbors=3, return_distance=False)[0]
    return dict(
        digit=int(votes.argmax()),
        votes=votes.tolist(),
        examples=[dict(label=int(y[i]), cells=x[i].tolist()) for i in indices],
    )


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.reply(
            Path(__file__).with_name("index.html").read_bytes(),
            "text/html; charset=utf-8",
        )

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.path != "/play" or not 0 < size <= 100000:
                raise ValueError
            result = play(json.loads(self.rfile.read(size)))
            self.reply(json.dumps(result).encode())
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
            self.reply(b'{"error":"Invalid input"}', status=400)


if __name__ == "__main__":
    print("Open http://127.0.0.1:8012", flush=True)
    HTTPServer(("127.0.0.1", 8012), Handler).serve_forever()
