# Notes

Hand-written working notes from building the engine and the hand-pose classifier. They are kept as they were written, including a few lines that were corrected later; the corrections are listed under each page.

## [mlp_init_forward_trace.png](mlp_init_forward_trace.png)

What `MLP(2, [3, 1], 'tanh')` builds in `__init__` (layers, neurons, weights, biases), and what one forward pass computes: each hidden neuron's `tanh(w·x + b)`, then the linear output neuron over the three hidden outputs. No graph exists until the forward pass runs.

## [backward_pass_trace.png](backward_pass_trace.png)

The first loop of `back_loop` traced by hand on a single example, with the graph simplified to the weights, biases and hidden outputs: the order nodes are popped from the stack, what goes into `seen`, and how `deps` counts every edge, including a node reached a second time (it is not pushed again, but its count still goes up).

Later corrected:
- A slip on the last line: it should read `loss.grad = 1.0`. The backward pass starts from dL/dL = 1, as in the code.

## [softmax_ce_gradient.png](softmax_ce_gradient.png)

The gradient of softmax cross-entropy with respect to the logits, derived for the two cases: the correct class (`p_k - 1`) and every other class (`p_j - 0`), which combine to `dL/dz = p - y`.

Later corrected:
- A miswrite in the middle of the page: d(e^z_j)/dz_j is written as `z_j` instead of `e^z_j`, which carries into the boxed `-z_j / S^2` (it should be `-e^z_j / S^2`). The derivation itself was right, and both cases and the final `p - y` came out correct.

## [confusion_matrix_counts.png](confusion_matrix_counts.png)

How true positives, false negatives, false positives and true negatives are read off a 3×3 confusion matrix for one class: the diagonal cell, the rest of its row, the rest of its column, and everything else.

Later corrected (small slips in writing the formulas down; the idea on the page is right, and `confusion_matrix_metrics.py` has the working versions):
- The false-positive sum swaps the indices: as the arrow down column 0 shows, it should run down the column (`mtx[j][i]` over `j`), not along the row.
- The false-negative line has a misplaced parenthesis; it should be `sum(mtx[i]) - tp`.
- In the small table on the left, the two cells next to the top-left TP are labelled TN; for class 0 they are false negatives.
