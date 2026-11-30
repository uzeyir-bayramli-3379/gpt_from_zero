# gpt_from_zero

A small deep-learning framework built from scratch in pure Python, with the goal of training a tiny GPT on top of it. No NumPy, no PyTorch: only the standard library.

The idea is to understand the "assembly language" of machine learning. Frameworks like PyTorch hide automatic differentiation, layers and the training loop behind a few lines of code. Building each piece by hand, and checking every gradient numerically, shows what those lines actually do.

**Status: work in progress.** The scalar autograd engine, a multilayer perceptron, softmax cross-entropy and the tests are done. The transformer is still ahead (see the roadmap below).

How this was built: I wrote the engine, MLP, cross-entropy loss, training code and most of the tests myself, and derived the softmax cross-entropy gradient by hand. `grad_check` and the cross-entropy test cases were written with AI help.

## What's here

| File | Contents |
|---|---|
| `engine.py` | The `V` autograd value, `Neuron`, `Layer`, `MLP`, the backward pass (`back_loop`), `zero_grad`, `change` (SGD update), `cross_entropy` and `grad_check` |
| `train_xor.py` | Trains a small MLP on XOR with mean squared error |
| `train_cross.py` | Trains a 3-class MLP with softmax cross-entropy on a small toy dataset |
| `test_grad.py` | Gradient checks for every operation, for whole networks and for the cross-entropy loss |

## Quick start

Requires Python 3 and nothing else.

```bash
python train_xor.py     # trains XOR and prints the loss and final predictions
python train_cross.py   # trains the 3-class classifier and prints class probabilities
python test_grad.py     # runs all gradient checks (raises an error if one fails)
```

## What the engine supports

- **Operations:** add, subtract, multiply, divide, power, negate, `exp`, `log`, `tanh`, `relu`
- **Layers:** `Neuron`, `Layer` and `MLP`, with a per-layer activation (`tanh`, `relu` or `linear`); the output layer is always linear, so it outputs logits
- **Losses:** mean squared error, and softmax cross-entropy (`cross_entropy(logits, one_hot_target)`)
- **Training:** plain gradient descent (`p.data -= lr * p.grad`)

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

Derived by hand, the gradient with respect to the logits simplifies to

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

## Results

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

## Limitations

- Scalar by design: every number is a separate Python object, which makes the code easy to read and slow to run. Training a network with about a thousand parameters takes several seconds per thousand examples. Practical sizes need the tensor version on the roadmap.
- Only plain gradient descent so far, with no mini-batching, no Adam and no GPU.
- The classifier has only been trained on toy data; a real dataset is the next step.

## Roadmap

- [x] Scalar autograd engine with iterative dependency-counted backward pass
- [x] Neurons, layers, MLP, per-layer activations
- [x] Gradient checks for every operation and network
- [x] XOR training
- [x] Softmax and cross-entropy loss
- [x] Classifier on real data (hand-gesture landmarks)
- [ ] Tensor version of the engine on NumPy (matrix multiply, broadcasting, reshape)
- [ ] `Embedding`, `LayerNorm`, GELU, Adam
- [ ] Causal self-attention and a transformer block
- [ ] Character-level tiny GPT: train it and generate text
