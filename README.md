# Long Short-Term Memory from Scratch in PyTorch

Hochreiter and Schmidhuber's 1997 paper, rebuilt in PyTorch. Measure with autograd how a plain recurrent network's gradient dies with the time lag, then build the paper's answer: the constant error carousel, the original gated memory cell, and the modern forget-gate cell verified weight for weight against nn.LSTM on the paper's own benchmarks.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** rnn_forward
- [x] **2.** gradient_vs_lag
- [x] **3.** carousel
- [x] **4.** lstm1997_cell
- [x] **5.** cell_gradient_horizon
- [x] **6.** lstm_cell
- [x] **7.** lstm_layer_vs_torch
- [x] **8.** forget_bias_horizon
- [x] **9.** adding_problem
- [x] **10.** train_and_compare
- [x] **11.** temporal_order
- [x] **12.** results_table

---

Built on Deep-ML.
