# Part B, Stage 3: neural-network challenger (PyTorch)

## Task 17: architecture

Input: the 30 preprocessed features produced by the same fitted preprocessing as Stage 2. Two hidden layers of 64 and 32 units; each hidden layer is Linear, then batch normalisation, then ReLU. One output unit (a plain linear layer, no batch normalisation and no ReLU) that returns a logit. All linear layers use He (Kaiming) initialisation.

| Layer | Parameters |
|---|---|
| Linear 30 to 64 | 1984 |
| BatchNorm 64 (scale and shift) | 128 |
| Linear 64 to 32 | 2080 |
| BatchNorm 32 (scale and shift) | 64 |
| Linear 32 to 1 | 33 |
| **Total by formula** | **4289** |

Counted with `sum(p.numel() for p in model.parameters())`: **4289**. The two counts are equal; an assertion confirms it.

## Task 18: loss and optimiser

Binary cross-entropy on the logits (`BCEWithLogitsLoss`, the combined sigmoid + BCE version), with the positive class weighted by negatives / positives = 14.28 to counter the class imbalance. Optimiser: Adam with an initial learning rate of 0.001.

## Task 19: training loop

Training uses a `DataLoader` with mini-batches of 256 and shuffling on. Each batch follows the five steps in order: zero the gradients, forward pass, loss, backward pass, optimiser step. Evaluation runs with `torch.no_grad()` and the model in evaluation mode. The validation set is a stratified 20 percent of the training set (seed 42).

## Task 20: scheduler, early stopping and checkpoint

`ReduceLROnPlateau` (mode max, factor 0.5, patience 3) halves the learning rate when validation PR-AUC stops improving; training stops early after 8 epochs without improvement, with a cap of 60 epochs. The learning rate was reduced 2 time(s). Result: best validation PR-AUC **0.2693** at epoch 18; early stopping triggered at epoch 26 (no improvement for 8 epochs).

| Epoch | Train loss | Validation PR-AUC | Learning rate |
|---|---|---|---|
| 1 | 1.3993 | 0.1218 | 0.001000 |
| 2 | 1.2035 | 0.2109 | 0.001000 |
| 3 | 1.1213 | 0.2373 | 0.001000 |
| 4 | 1.0785 | 0.2539 | 0.001000 |
| 5 | 1.0442 | 0.2605 | 0.001000 |
| 6 | 1.0212 | 0.2665 | 0.001000 |
| 7 | 1.0013 | 0.2653 | 0.001000 |
| 8 | 0.9771 | 0.2633 | 0.001000 |
| 9 | 0.9657 | 0.2661 | 0.001000 |
| 10 | 0.9511 | 0.2673 | 0.001000 |
| 11 | 0.9433 | 0.2668 | 0.001000 |
| 12 | 0.9258 | 0.2641 | 0.001000 |
| 13 | 0.9111 | 0.2666 | 0.001000 |
| 14 | 0.9038 | 0.2628 | 0.001000 |
| 15 | 0.8845 | 0.2655 | 0.000500 |
| 16 | 0.8790 | 0.2666 | 0.000500 |
| 17 | 0.8722 | 0.2666 | 0.000500 |
| 18 | 0.8637 | 0.2693 | 0.000500 |
| 19 | 0.8616 | 0.2682 | 0.000500 |
| 20 | 0.8563 | 0.2675 | 0.000500 |
| 21 | 0.8470 | 0.2595 | 0.000500 |
| 22 | 0.8438 | 0.2646 | 0.000500 |
| 23 | 0.8318 | 0.2670 | 0.000250 |
| 24 | 0.8260 | 0.2680 | 0.000250 |
| 25 | 0.8265 | 0.2675 | 0.000250 |
| 26 | 0.8231 | 0.2670 | 0.000250 |

The best weights were saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`, reloaded into a freshly constructed model, and the validation logits matched (maximum absolute difference 0.00e+00, below 1e-6; asserted in the code).

[Write in your own words: what the learning-rate column shows about the scheduler and why early stopping protects against overfitting.]
