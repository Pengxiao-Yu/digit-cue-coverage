# How far does a counterexample travel?

A controlled study of shortcut learning on handwritten digits. A 10-way synthetic metadata cue initially encodes the digit perfectly. How should a fixed number of cue edits be allocated across training classes?

## Reproduce

Tested with Python 3.14 on macOS, Apple M1 Pro, one CPU thread for PyTorch. No GPU, model download or network access is needed after package installation. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyze.py
python figures.py
python experiment.py --out replay
python verify.py replay
```

To replace the archived results, run `python experiment.py` and then run the analysis and plotting commands again. The optional `--data` argument takes the unmodified scikit-learn digits.csv.gz. Verification expects the pinned environment. Floating point differences on other platforms can change individual classifications.

## Design

- [scikit-learn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) contains 1,797 images from the [UCI optical recognition dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits). A SHA-256 check covers the uncompressed pixel and label matrix. Split seed 301 selects 100 training and 30 validation rows per digit, with the other 497 for testing. Indices refer to the original library ordering.
- The inputs are 64 pixels divided by 16 followed by ten metadata values. The metadata is a scaled one-hot vector, or all zero in the pixels control. Only the cue changes. The labels and handwriting stay fixed. Each run uses a 74–96–48–10 ReLU MLP and cross entropy, AdamW at 0.003, weight decay 0.01, 40 epochs, batches of 100. No early stopping. Seeds 0–9 pair initialization and minibatch order across conditions.
- For amplitudes 2 and 4, aligned training is compared with 10%, 20% and 40% replacements. Spread edits the same fraction in each class. Focused edits all examples from 1, 2 or 4 cyclically rotated classes. Their multisets of nonzero modular offsets agree. At 20% and amplitude 4, middle edits 40 examples in each of five classes. Swap2 exchanges two opposite classes, swap10 shifts 20 per class by five and balanced cycles through all nine wrong offsets within each class. The last three keep exactly 100 occurrences of every cue.
- Each row in results/runs.jsonl stores one run. Validation pairs are epoch and accuracy on the +1 shift. Predictions are indexed by test row then forced cue, shape 497 by 10. results/split.json stores split indices, test labels and versions. The archive contains 190 fits. No trained weights are needed for analysis.

## Read the output

All scores are percentages. Aligned uses the matching cue. Conflict averages the nine mismatches per image. Robust requires success for every cue. Follow counts predictions equal to the wrong cue. In and out use the rotating focused subset and its complement for the same seed, with the actual selected classes for middle and swap2. The empty subset is printed as zero. Val uses the last validation checkpoint. Standard deviations use ten seed-level scores. Paired gaps subtract focused from spread. The seed range describes optimization, edit sampling and class rotation on a fixed split.

![Budget and amplitude comparison](results/budget.png)

![Per-class accuracy by cue](results/matrix.png)

## Credits

Pengxiao Yu, individual project. OpenAI Codex assisted with research design, code, local execution, analysis and report drafting. The implementation uses PyTorch, NumPy, scikit-learn and Matplotlib. The experiment is inspired by Geirhos et al. (2020), Kaushik et al. (2020) and Goel et al. (2020). No external training scripts or pretrained weights are used.
