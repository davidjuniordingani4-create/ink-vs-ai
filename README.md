# Ink vs AI

Can you write a seven that looks like a one to a computer? Draw a digit, inspect the three most similar training images and watch the model change its mind. Start a **45-second sprint** to see how many prompts you can match.

![A seven drawn on the sketch pad and the model's nearest neighbours](demo.png)

## Play on your laptop

Use Python 3.11 or 3.12. From the project folder in Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open [the drawing pad](http://127.0.0.1:8012). Draw one large digit with a mouse or touch. Free play updates after each stroke. In sprint mode press **Submit** to score or **Skip** for a new prompt. The Python server runs on localhost. Drawings are processed in memory.

## What the model sees

1. The browser samples the drawing as a 64 × 64 opacity map.
2. NumPy crops the ink, centres it and pools it into an 8 × 8 grid scaled to 0–16.
3. A distance-weighted seven-neighbour classifier votes on the digit. Vote shares measure agreement among neighbours, not calibrated probabilities.
4. Expand the confusion matrix to compare true labels in rows with predictions in columns.

## Evaluation

Using [scikit-learn’s digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), the model classified **354 of 360 held-out examples correctly (98.3%)** in a stratified 80/20 split with seed 42. Training used the remaining 1,437 images. The test split uses dataset images, not live sketches. Stroke width, drawing style and preprocessing can change performance on the pad.

Run `python -m unittest` in the activated environment to check translation invariance, input validation, vote totals and evaluation consistency.
