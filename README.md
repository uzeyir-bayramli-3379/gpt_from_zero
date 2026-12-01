# gpt_from_zero

A small deep-learning framework built from scratch in pure Python, with the goal of training a tiny GPT on top of it. The engine uses no NumPy and no PyTorch: only the standard library.

The idea is to understand the "assembly language" of machine learning. Frameworks like PyTorch hide automatic differentiation, layers and the training loop behind a few lines of code. Building each piece by hand, and checking every gradient numerically, shows what those lines actually do.

**Status: work in progress.** The scalar autograd engine, a multilayer perceptron, softmax cross-entropy and the tests are done, and the engine has been used to train a hand-pose classifier on real webcam data that runs live. The transformer is still ahead (see the roadmap below).

## What's here

**The engine and its tests**

| File | Contents |
|---|---|
| `engine.py` | The `V` autograd value, `Neuron`, `Layer`, `MLP`, the backward pass (`back_loop`), `zero_grad`, `change` (SGD update), `cross_entropy` and `grad_check` |
| `train_xor.py` | Trains a small MLP on XOR with mean squared error |
| `train_cross.py` | Trains a 3-class MLP with softmax cross-entropy on a small toy dataset |
| `test_grad.py` | Gradient checks for every operation, for whole networks and for the cross-entropy loss |

**The hand-pose classifier** (see [Hand-pose classifier on real data](#hand-pose-classifier-on-real-data))

| File | Contents |
|---|---|
| `csv_loader.py` | `load_csv`: reads a landmark CSV into feature lists and integer labels |
| `train_test_splitter.py` | Groups rows by class, one-hot encodes the labels and makes the per-class 80/20 block split (`preparation_pipe`) |
| `training_on_batches.py` | Mini-batch training with learning-rate decay, live plots of the batch loss and the full training loss, saves the weights as JSON |
| `confusion_matrix_metrics.py` | `load_model` (rebuilds an MLP and loads saved weights, with a size check), confusion matrix, precision, recall, F1 and accuracy |
| `use_model_with_camera.py` | Live webcam demo: MediaPipe landmarks → the same preprocessing → the trained MLP; keys `0`/`1`/`2` save the current frame with its true label to `test_camera.csv` |
| `params_63-16-3_lr0.1_decay0.995_seed0_400steps.json` | The trained model's 1075 weights |
| `vulcan_gesture_data.csv` | Training data: 1207 frames, 63 landmark features plus a label |
| `test_camera.csv` | A separate live test session: 712 labelled frames |
| `matplotting/` | Loss curves for the runs described below |

**Notes**

| File | Contents |
|---|---|
| `notes/` | Hand-written working notes: the MLP forward pass, a hand trace of `back_loop`, the softmax cross-entropy gradient and confusion-matrix counting (see [notes/README.md](notes/README.md)) |

## Quick start

The engine and its tests need Python 3 and nothing else:

```bash
python train_xor.py     # trains XOR and prints the loss and final predictions
python train_cross.py   # trains the 3-class classifier and prints class probabilities
python test_grad.py     # runs all gradient checks (raises an error if one fails)
```

The hand-pose scripts use extra libraries only around the engine, never for the model's math: `matplotlib` for the training plots, and `opencv-python`, `numpy` and `mediapipe==0.10.9` for the webcam demo. MediaPipe 0.10.9 needs Python 3.8–3.11; newer MediaPipe releases removed the `mp.solutions` API the demo uses.

```bash
python training_on_batches.py        # trains the classifier and saves its weights
python confusion_matrix_metrics.py   # evaluates the saved model on test_camera.csv
python use_model_with_camera.py      # live webcam demo (q to quit)
```

## What the engine supports

- **Operations:** add, subtract, multiply, divide, power, negate, `exp`, `log`, `tanh`, `relu`
- **Layers:** `Neuron`, `Layer` and `MLP`, with a per-layer activation (`tanh`, `relu` or `linear`); the output layer is always linear, so it outputs logits
- **Losses:** mean squared error, and softmax cross-entropy (`cross_entropy(logits, one_hot_target)`)
- **Training:** gradient descent (`p.data -= lr * p.grad`), used with mini-batches and a decaying learning rate in the hand-pose training script

## How it works

Every number is a `V` object that stores its value, its gradient, the values it was computed from, and a small closure that knows its own local derivative. Running a forward pass builds a computation graph as a side effect.

The backward pass (`back_loop`) visits the graph in an order that is safe for the chain rule:

1. Walk the graph once and count, for every node, how many other nodes consume it.
2. Start from the loss with gradient 1.
3. Process a node only after all of its consumers have passed their gradient to it (the count reaches zero), then push the gradient into its inputs with `+=`.

This is the same dependency-counting idea PyTorch's autograd uses. It is iterative, so it does not hit Python's recursion limit on deep graphs, and the `+=` is what makes a weight that is used in many places (or by many training examples) collect the sum of all of their contributions.

### Softmax cross-entropy

`cross_entropy` is built from the engine's own `exp`, `/` and `log`, so autograd computes its gradient with no extra code:

```
p_i = exp(z_i - m) / sum_j exp(z_j - m)      m = max(z), a plain float
L   = -sum_i y_i * log(p_i)
```

Subtracting the maximum logit `m` stops `exp` from overflowing and does not change the probabilities. Because the result does not depend on `m`, it is taken as a constant and no gradient flows through it.

Derived by hand ([notes](notes/softmax_ce_gradient.png)), the gradient with respect to the logits simplifies to

```
dL/dz = p - y
```

and backprop through the composed graph reproduces it. For logits `[2, 1, 0.1]` with target `[1, 0, 0]`, the loss is `0.417` and the logit gradients are `[-0.341, 0.242, 0.099]`.

## Testing

Backpropagation bugs do not crash anything; the network just trains badly. So every operation and every network is verified against a numerical gradient (central differences):

```
numeric slope = (loss(w + eps) - loss(w - eps)) / (2 * eps)
```

`test_grad.py` asserts that backprop and the numerical slope agree to within `1e-8`. Current worst-case differences:

| Check | Difference |
|---|---|
| Single operations (`exp`, `log`, `relu`, `div`, `tanh`, sigmoid, ...) | about `1e-11` to `2e-10` |
| `tanh` network / `relu` network | `1.6e-10` / `1.4e-10` |
| Cross-entropy, correct class has the highest logit | `1.1e-10` |
| Cross-entropy, correct class has the lowest logit | `1.2e-10` |
| Cross-entropy, logits around 1000 (tests the max subtraction) | `2.0e-09` |

Two things worth knowing:

- ReLU has a corner at 0, so the check can report a false failure when a pre-activation sits exactly at 0. The test therefore uses nonzero biases for the ReLU network.
- The large-logit case has a bigger difference because a nudge of `1e-6` is a much smaller relative change at 1000, so the numerical slope is noisier. Without the max subtraction, `exp(1000)` would overflow and this test would crash.

## Results on toy data

XOR with `MLP(2, [8, 1], 'tanh')`, mean squared error, learning rate 0.1, 350 steps:

```
loss: 1.0076 -> 1.5e-08
[0, 0] target: -1  pred: -1.0
[0, 1] target:  1  pred:  1.0
[1, 0] target:  1  pred:  1.0
[1, 1] target: -1  pred: -1.0
```

3-class toy problem with `MLP(2, [4, 3], 'tanh')`, cross-entropy, learning rate 0.1, 300 steps. Nine 2D points in three well-separated clusters; accuracy is measured on the training points themselves, so this checks that the pipeline trains end to end, not that it generalizes:

```
loss: 0.946 -> 0.023
9 / 9 correct, probability of the correct class 0.97-0.98 on every point
```

## Hand-pose classifier on real data

The first real task for the engine: classifying static hand poses from a webcam. The data, the preprocessing and the original PyTorch version come from my earlier project, [hand_pose_detector_trainedAI](https://github.com/uzeyir-bayramli-3379/hand_pose_detector_trainedAI). Here the same task is trained and run entirely on this engine.

### Data

MediaPipe Hands detects 21 hand landmarks per frame. Each frame becomes 63 features (21 landmarks × x, y, z), made relative to the wrist and divided by the wrist-to-index-knuckle distance, so position in the frame and hand size drop out and only the hand's shape is left. The live demo applies exactly the same preprocessing.

By design, this puts the wrist at the origin, so its three coordinates are 0 in every frame. They carry no information, and their weights never receive a gradient (the gradient of a weight is proportional to its input), so the model effectively uses the other 60 features.

| Label | Class | Training frames |
|---|---|---|
| 0 | Vulcan salute | 305 |
| 1 | Open palm | 484 |
| 2 | Other (not one of the two gestures) | 418 |

All frames are of one person's hand, recorded in one session.

The "other" class was recorded mostly as peace signs, so it covers only a narrow range of non-gesture poses.

### Split

Consecutive frames from a recording are nearly identical, so a random split would put near-copies of training frames into the test set and inflate the accuracy. Instead, each class is split in file order: the first 80% of its frames for training and the last 20% for testing. That gives 965 training and 242 test frames.

### Training

- Model: `MLP(63, [16, 3], 'relu')`, 1075 parameters
- Mini-batches of 32 frames sampled at random from the training set, cross-entropy loss
- Plain gradient descent, learning rate 0.1, multiplied by 0.995 after every step
- 400 steps (about 13 passes over the training set), `random.seed(0)`

The learning-rate decay came from a comparison. With a constant learning rate of 0.1, the loss on the full training set went back up several times late in training (for example from 0.34 to 0.43 around step 100): the steps had become too large near the minimum and kept overshooting. The batch loss alone could not show this, because a single hard batch also spikes; the full-training-set loss, computed every 20 to 25 steps, separates the two. With the 0.995 decay the full-training-set loss falls smoothly to about 0.13.

![Full training-set loss with learning-rate decay](matplotting/gestures_63-16-3_lr0.1_decay0.995_seed0_400steps_full_train_loss.png)

The full training-set loss of the saved model is `0.12174366005370184`. Loading the weights file and recomputing it must give exactly this number, which makes it a check that saving and loading work.

### Results

**Held-out block of the training session (242 frames): 242 / 242 correct.**

To check that the evaluation code can report a failure at all, I also ran a briefly trained model (full training-set loss about 0.91). It got 181 / 242: it labelled every Vulcan salute as an open palm, which also shows that Vulcan versus open palm is the hardest boundary for the model to learn.

**Separate live session (712 frames): 94.1% accuracy.** These frames were recorded later with the live demo, labelled by pressing the class key while holding the pose, and never used for training.

Confusion matrix (rows: true class, columns: predicted class):

| | Vulcan | Open palm | Other |
|---|---|---|---|
| **Vulcan** (264) | 264 | 0 | 0 |
| **Open palm** (221) | 28 | 193 | 0 |
| **Other** (227) | 8 | 6 | 213 |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Vulcan | 88.0% | 100.0% | 93.6% |
| Open palm | 97.0% | 87.3% | 91.9% |
| Other | 100.0% | 93.8% | 96.8% |

Peace signs stood out in the live test: they were recognised as "other" almost every time. That follows from the training data, where the "other" class was recorded mostly as peace signs, so the model learned that pose particularly well.

### Limitations of this result

- One person, one camera, similar lighting. The live session is a different recording, but the same hand, so 94.1% is not a measure of how well it works for other people.
- The "other" class was trained almost only on peace signs. A wider range of non-gesture poses in the training data is the obvious next improvement.
- The live test was labelled by the same person who recorded it, one key press per frame.

## Limitations

- Scalar by design: every number is a separate Python object, which makes the code easy to read and slow to run. One forward pass over the 965 training frames builds about two million `V` objects. Practical sizes need the tensor version on the roadmap.
- Plain gradient descent only: no Adam and no GPU.

## Roadmap

- [x] Scalar autograd engine with iterative dependency-counted backward pass
- [x] Neurons, layers, MLP, per-layer activations
- [x] Gradient checks for every operation and network
- [x] XOR training
- [x] Softmax and cross-entropy loss
- [x] Classifier on real data (hand-pose landmarks)
- [ ] Tensor version of the engine on NumPy (matrix multiply, broadcasting, reshape)
- [ ] `Embedding`, `LayerNorm`, GELU, Adam
- [ ] Causal self-attention and a transformer block
- [ ] Character-level tiny GPT: train it and generate text

## References

- [hand_pose_detector_trainedAI](https://github.com/uzeyir-bayramli-3379/hand_pose_detector_trainedAI): the earlier PyTorch project the data and preprocessing come from
- [Dynamically updating plot in matplotlib](https://stackoverflow.com/questions/10944621/dynamically-updating-plot-in-matplotlib) (Stack Overflow): the live loss plots
- [matplotlib `Axes.autoscale`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.autoscale.html): rescaling the x-axis while keeping a fixed y-range
- [Confusion Matrix in Machine Learning](https://www.geeksforgeeks.org/machine-learning/confusion-matrix-machine-learning/) (GeeksforGeeks): confusion matrix, precision, recall and F1
- [`csv` — CSV File Reading and Writing](https://docs.python.org/3/library/csv.html) (Python docs): loading the data and logging the live test set
