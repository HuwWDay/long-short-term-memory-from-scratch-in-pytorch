"""
Long Short-Term Memory from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - rnn_forward
import torch
import torch.nn as nn

def init_rnn(d, h, seed, scale=0.5):
    """
    Initializes RNN parameters.
    
    Returns:
        dict: {'Wx': nn.Parameter (h, d), 
               'Wh': nn.Parameter (h, h), 
               'b': nn.Parameter (h,)}
    """
    torch.manual_seed(seed)
    Wx = nn.Parameter(scale * torch.randn(h, d))
    Wh = nn.Parameter(scale * torch.randn(h, h))
    b = nn.Parameter(torch.zeros(h))
    return {'Wx': Wx, 'Wh': Wh, 'b': b}

def rnn_step(x, h_prev, p):
    """
    Computes a single step of the RNN:
        h_t = tanh(x @ Wx.T + h_prev @ Wh.T + b)
        
    Args:
        x: Input tensor of shape (B, d)
        h_prev: Previous hidden state of shape (B, h)
        p: Dict containing parameters {'Wx', 'Wh', 'b'}
        
    Returns:
        torch.Tensor of shape (B, h)
    """
    return torch.tanh(x @ p['Wx'].T + h_prev @ p['Wh'].T + p['b'])

def rnn_forward(X, p):
    """
    Runs the RNN over a sequence of inputs from an initial zero state.
    
    Args:
        X: Input tensor of shape (B, T, d)
        p: Dict containing parameters {'Wx', 'Wh', 'b'}
        
    Returns:
        torch.Tensor of shape (B, T, h) containing all hidden states.
    """
    B, T, _ = X.shape
    h_dim = p['Wh'].shape[0]
    
    # Initialize initial hidden state to zeros on the same device and dtype as X
    h_t = torch.zeros(B, h_dim, device=X.device, dtype=X.dtype)
    hidden_states = []
    
    for t in range(T):
        h_t = rnn_step(X[:, t, :], h_t, p)
        hidden_states.append(h_t)
        
    return torch.stack(hidden_states, dim=1)

# Step 2 - gradient_vs_lag
import math
import numpy as np
import torch

def gradient_vs_lag(forward, X, lags):
    """
    Computes L2 gradient norms of the input at time step T - 1 - lag with respect
    to the sum of the last time step's hidden states.
    
    Args:
        forward: Callable mapping X of shape (B, T, d) to states of shape (B, T, h).
        X: Input tensor of shape (B, T, d).
        lags: Iterable of non-negative integer lags.
        
    Returns:
        List of float L2 norms of the gradient for each lag.
    """
    X_input = X.clone().detach().requires_grad_(True)
    states = forward(X_input)  # Shape: (B, T, h)
    
    T = states.shape[1]
    # Loss is the sum of the last step's states
    loss = states[:, -1, :].sum()
    loss.backward()
    
    # X_input.grad has shape (B, T, d)
    grad = X_input.grad
    norms = []
    for lag in lags:
        step_idx = T - 1 - lag
        # Compute Frobenius / L2 norm over (B, d) at the target time step
        step_norm = torch.linalg.norm(grad[:, step_idx, :]).item()
        norms.append(float(step_norm))
        
    return norms

def decay_rate(lags, norms):
    """
    Computes the least-squares slope of log(norms) against lags.
    
    Args:
        lags: Array-like of integer lags.
        norms: Array-like of gradient norms.
        
    Returns:
        float: The slope of the least-squares fit line.
    """
    x = np.asarray(lags, dtype=np.float64)
    y = np.log(np.asarray(norms, dtype=np.float64))
    
    # Fit degree 1 polynomial: y = slope * x + intercept
    slope, _ = np.polyfit(x, y, deg=1)
    return float(slope)

def half_life(rate):
    """
    Computes the half-life from the decay rate: ln(0.5) / rate for rate < 0,
    otherwise returns float('inf').
    
    Args:
        rate: float decay rate (slope).
        
    Returns:
        float: Half-life in time steps, or float('inf').
    """
    if rate < 0:
        return math.log(0.5) / rate
    return float('inf')

# Step 3 - carousel
import torch


def carousel_forward(U):
    return torch.cumsum(U, dim=1)


def carousel_gain(T, h, lag):
    U = torch.randn(1, T, h, requires_grad=True)
    C = carousel_forward(U)
    C[0, -1].sum().backward()
    return U.grad[0, T - 1 - lag]


def is_constant_error(T, h):
    ones = torch.ones(h)
    return all(
        torch.allclose(carousel_gain(T, h, lag), ones)
        for lag in range(T)
    )

# Step 4 - lstm1997_cell
import torch
import torch.nn as nn


class LSTM1997Cell(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate_i = nn.Linear(d + h, h)
        self.gate_o = nn.Linear(d + h, h)
        self.cand = nn.Linear(d + h, h)
        self.h = h

    def forward(self, x, state):
        h_prev, c_prev = state
        xh = torch.cat([x, h_prev], dim=-1)
        i = torch.sigmoid(self.gate_i(xh))
        o = torch.sigmoid(self.gate_o(xh))
        g = torch.tanh(self.cand(xh))
        c = c_prev + i * g
        h = o * torch.tanh(c)
        return (h, c)


def run_cell(cell, X, h):
    B, T, _ = X.shape
    h_t = torch.zeros(B, h, dtype=X.dtype, device=X.device)
    c_t = torch.zeros(B, h, dtype=X.dtype, device=X.device)
    hs, cs = [], []
    for t in range(T):
        h_t, c_t = cell(X[:, t], (h_t, c_t))
        hs.append(h_t)
        cs.append(c_t)
    return torch.stack(hs, dim=1), torch.stack(cs, dim=1)


def gate_values(cell, x, state):
    h_prev, _ = state
    xh = torch.cat([x, h_prev], dim=-1)
    return {
        "i": torch.sigmoid(cell.gate_i(xh)),
        "o": torch.sigmoid(cell.gate_o(xh)),
        "g": torch.tanh(cell.cand(xh)),
    }

# Step 5 - cell_gradient_horizon
import torch


def state_gradient_vs_lag(cell, X, lags):
    return gradient_vs_lag(lambda x: run_cell(cell, x, cell.h)[1], X, lags)


def compare_decay(rnn_params, cell, X, lags):
    rnn_norms = gradient_vs_lag(lambda x: rnn_forward(x, rnn_params), X, lags)
    cell_norms = state_gradient_vs_lag(cell, X, lags)
    rnn_rate = decay_rate(lags, rnn_norms)
    cell_rate = decay_rate(lags, cell_norms)
    return (rnn_rate, cell_rate)


def carousel_wins(rates):
    rnn_rate, cell_rate = rates
    return bool(abs(cell_rate) < abs(rnn_rate))

# Step 6 - lstm_cell
import math
import torch
import torch.nn as nn


class LSTMCell(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        stdv = 1.0 / math.sqrt(h)
        self.W_ih = nn.Parameter(torch.empty(4 * h, d).uniform_(-stdv, stdv))
        self.W_hh = nn.Parameter(torch.empty(4 * h, h).uniform_(-stdv, stdv))
        self.b_ih = nn.Parameter(torch.empty(4 * h).uniform_(-stdv, stdv))
        self.b_hh = nn.Parameter(torch.empty(4 * h).uniform_(-stdv, stdv))

    def forward(self, x, state):
        h_prev, c_prev = state
        z = x @ self.W_ih.T + self.b_ih + h_prev @ self.W_hh.T + self.b_hh
        i_gate, f_gate, g_gate, o_gate = z.chunk(4, dim=-1)
        i = torch.sigmoid(i_gate)
        f = torch.sigmoid(f_gate)
        g = torch.tanh(g_gate)
        o = torch.sigmoid(o_gate)
        c = f * c_prev + i * g
        h = o * torch.tanh(c)
        return (h, c)


def set_forget_bias(cell, value):
    h = cell.h
    with torch.no_grad():
        cell.b_ih[h : 2 * h].fill_(value / 2.0)
        cell.b_hh[h : 2 * h].fill_(value / 2.0)
    return cell


def param_count(cell):
    return sum(p.numel() for p in cell.parameters())

# Step 7 - lstm_layer_vs_torch
import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.cell = LSTMCell(d, h)

    def forward(self, X, state=None):
        B, T, _ = X.shape
        if state is None:
            h_t = torch.zeros(B, self.h, dtype=X.dtype, device=X.device)
            c_t = torch.zeros(B, self.h, dtype=X.dtype, device=X.device)
        else:
            h_t, c_t = state

        hs = []
        for t in range(T):
            h_t, c_t = self.cell(X[:, t], (h_t, c_t))
            hs.append(h_t)

        H = torch.stack(hs, dim=1) if hs else torch.empty(B, 0, self.h, dtype=X.dtype, device=X.device)
        return H, (h_t, c_t)


def copy_from_torch(ours, ref):
    with torch.no_grad():
        ours.cell.W_ih.copy_(ref.weight_ih_l0)
        ours.cell.W_hh.copy_(ref.weight_hh_l0)
        ours.cell.b_ih.copy_(ref.bias_ih_l0)
        ours.cell.b_hh.copy_(ref.bias_hh_l0)
    return ours


def max_abs_diff(ours, ref, X):
    with torch.no_grad():
        H_ours, _ = ours(X)
        H_ref, _ = ref(X)
        return (H_ours - H_ref).abs().max().item()

# Step 8 - forget_bias_horizon
import torch


def horizon(lstm, X, biases):
    T = X.shape[1]
    norms = []
    for bias in biases:
        set_forget_bias(lstm.cell, bias)
        lag_norms = gradient_vs_lag(lambda Z: lstm(Z)[1][1].unsqueeze(1), X, [T - 1])
        norms.append(lag_norms[0])
    return norms


def bias_for_horizon(lstm, X, biases, threshold):
    norms = horizon(lstm, X, biases)
    for bias, norm in sorted(zip(biases, norms), key=lambda pair: pair[0]):
        if norm >= threshold:
            return bias
    return None

# Step 9 - adding_problem
import torch
import torch.nn as nn


def adding_problem(n, T, gen):
    vals = torch.rand(n, T, generator=gen)
    markers = torch.zeros(n, T)
    for i in range(n):
        idx = torch.randperm(T, generator=gen)[:2]
        markers[i, idx] = 1.0
    X = torch.stack([vals, markers], dim=-1)
    y = (vals * markers).sum(dim=1, keepdim=True)
    return X, y


class SequenceRegressor(nn.Module):
    def __init__(self, core, h):
        super().__init__()
        self.core = core
        self.head = nn.Linear(h, 1)

    def forward(self, X):
        out, _ = self.core(X)
        return self.head(out[:, -1])


def baseline_mse(y):
    return ((y - y.mean()) ** 2).mean().item()

# Step 10 - train_and_compare
import torch
import torch.nn as nn


def train_regressor(model, X, y, steps, lr=5e-3, batch=32, seed=0, clip=1.0):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    n = X.shape[0]
    losses = []

    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (batch,), generator=gen)
        optimizer.zero_grad()
        pred = model(X[idx])
        loss = loss_fn(pred, y[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        losses.append(loss.item())

    return losses


def evaluate_mse(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X)
        return ((pred - y) ** 2).mean().item()


def compare_on_adding(T, steps, seed=0):
    gen = torch.Generator().manual_seed(seed)
    X_train, y_train = adding_problem(2000, T, gen)
    X_test, y_test = adding_problem(500, T, gen)

    torch.manual_seed(seed)
    lstm_model = SequenceRegressor(nn.LSTM(2, 32, batch_first=True), 32)
    train_regressor(lstm_model, X_train, y_train, steps, seed=seed)

    torch.manual_seed(seed)
    rnn_model = SequenceRegressor(nn.RNN(2, 32, batch_first=True), 32)
    train_regressor(rnn_model, X_train, y_train, steps, seed=seed)

    return {
        "baseline": round(baseline_mse(y_test), 4),
        "lstm": round(evaluate_mse(lstm_model, X_test, y_test), 4),
        "rnn": round(evaluate_mse(rnn_model, X_test, y_test), 4),
    }

# Step 11 - temporal_order
import torch
import torch.nn as nn


def temporal_order(n, T, gen):
    S = torch.randint(0, 4, (n, T), generator=gen)
    labels = torch.empty(n, dtype=torch.long)
    for i in range(n):
        p1 = torch.randint(0, T // 2, (1,), generator=gen).item()
        p2 = torch.randint(T // 2, T, (1,), generator=gen).item()
        first = torch.randint(0, 2, (1,), generator=gen).item()
        second = torch.randint(0, 2, (1,), generator=gen).item()
        S[i, p1] = 4 + first
        S[i, p2] = 4 + second
        labels[i] = 2 * first + second
    return S, labels


class SequenceClassifier(nn.Module):
    def __init__(self, core, h, n_classes=4):
        super().__init__()
        self.embed = nn.Embedding(6, core.input_size)
        self.core = core
        self.head = nn.Linear(h, n_classes)

    def forward(self, S):
        out, _ = self.core(self.embed(S))
        return self.head(out[:, -1])


def train_classifier(model, S, labels, steps, lr=3e-3, batch=32, seed=0):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    n = S.shape[0]
    losses = []

    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (batch,), generator=gen)
        optimizer.zero_grad()
        logits = model(S[idx])
        loss = loss_fn(logits, labels[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())

    return losses


def accuracy(model, S, labels):
    model.eval()
    with torch.no_grad():
        preds = model(S).argmax(dim=-1)
        return (preds == labels).float().mean().item()

# Step 12 - results_table
import re
import torch
import torch.nn as nn


def paper_table(T_add, steps_add, T_order, steps_order, seed=0):
    add_res = compare_on_adding(T_add, steps_add, seed=seed)
    add_line = (
        f"adding problem T={T_add}: "
        f"baseline {add_res['baseline']:.4f} "
        f"lstm {add_res['lstm']:.4f} "
        f"rnn {add_res['rnn']:.4f}"
    )

    gen = torch.Generator().manual_seed(seed)
    S_train, y_train = temporal_order(2000, T_order, gen)
    S_test, y_test = temporal_order(400, T_order, gen)

    torch.manual_seed(seed)
    lstm_clf = SequenceClassifier(nn.LSTM(8, 32, batch_first=True), 32)
    train_classifier(lstm_clf, S_train, y_train, steps_order, seed=seed)

    torch.manual_seed(seed)
    rnn_clf = SequenceClassifier(nn.RNN(8, 32, batch_first=True), 32)
    train_classifier(rnn_clf, S_train, y_train, steps_order, seed=seed)

    lstm_acc = accuracy(lstm_clf, S_test, y_test)
    rnn_acc = accuracy(rnn_clf, S_test, y_test)
    order_line = f"temporal order T={T_order}: chance 0.25 lstm {lstm_acc:.3f} rnn {rnn_acc:.3f}"

    return [add_line, order_line]


def lstm_wins(lines):
    def parse_scores(line):
        m = re.search(r"lstm\s+([0-9.]+)\s+rnn\s+([0-9.]+)", line)
        return float(m.group(1)), float(m.group(2))

    add_lstm, add_rnn = parse_scores(lines[0])
    order_lstm, order_rnn = parse_scores(lines[1])
    return bool(add_lstm < add_rnn and order_lstm > order_rnn)

