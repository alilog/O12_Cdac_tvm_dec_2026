"""
PyTorch Equivalent: Sigmoid Model, Binary Cross-Entropy Loss, Gradient Descent & Evaluation (.py)
Mirrors the NumPy implementation using PyTorch tensors, autograd/vectorized gradients,
and matching numerical outputs.
"""

import numpy as np
import torch


def compute_sigmoid(z):
    """Numerically stable sigmoid over scalars, NumPy arrays, or PyTorch tensors."""
    z_t = torch.as_tensor(z, dtype=torch.float64)
    out = torch.empty_like(z_t, dtype=torch.float64)
    pos_mask = z_t >= 0
    neg_mask = ~pos_mask
    out[pos_mask] = 1.0 / (1.0 + torch.exp(-z_t[pos_mask]))
    exp_z = torch.exp(z_t[neg_mask])
    out[neg_mask] = exp_z / (1.0 + exp_z)
    if out.ndim == 0:
        return float(out.item())
    return out


def compute_sigmoid_derivative(prob):
    """Derivative sigma'(z) expressed in terms of activation prob = sigma(z)."""
    p = torch.as_tensor(prob, dtype=torch.float64)
    return p * (1.0 - p)


def compute_bce_cost(y_true, y_pred, eps=1e-15):
    """Mean binary cross-entropy cost with safe probability clipping."""
    y_t = torch.as_tensor(y_true, dtype=torch.float64).reshape(-1)
    y_p = torch.clamp(torch.as_tensor(y_pred, dtype=torch.float64).reshape(-1), min=eps, max=1.0 - eps)
    per_sample = -(y_t * torch.log(y_p) + (1.0 - y_t) * torch.log(1.0 - y_p))
    return float(torch.mean(per_sample).item())


def compute_gradients(X, y_true, y_pred):
    """Compute vectorized gradients dJ/dw and dJ/db for sigmoid + binary cross-entropy."""
    X_t = torch.as_tensor(X, dtype=torch.float64)
    y_t = torch.as_tensor(y_true, dtype=torch.float64).reshape(-1)
    y_p = torch.as_tensor(y_pred, dtype=torch.float64).reshape(-1)
    m = X_t.shape[0]
    dz = y_p - y_t
    dw = (X_t.T @ dz) / m
    db = float(torch.mean(dz).item())
    return dw, db


def apply_threshold(probs, threshold=0.5):
    """Convert probabilities into binary class predictions (0 or 1) using threshold."""
    p = torch.as_tensor(probs, dtype=torch.float64)
    return (p >= threshold).to(torch.int64)


def evaluate_predictions(y_true, y_prob, threshold=0.5):
    """Compute TP, TN, FP, FN, and accuracy at a given probability threshold."""
    y_t = torch.as_tensor(y_true, dtype=torch.int64).reshape(-1)
    y_hat = apply_threshold(y_prob, threshold=threshold).reshape(-1)
    tp = int(torch.sum((y_t == 1) & (y_hat == 1)).item())
    tn = int(torch.sum((y_t == 0) & (y_hat == 0)).item())
    fp = int(torch.sum((y_t == 0) & (y_hat == 1)).item())
    fn = int(torch.sum((y_t == 1) & (y_hat == 0)).item())
    acc = (tp + tn) / max(1, len(y_t))
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "accuracy": acc}


def fit_logistic_regression(X, y, lr=0.1, epochs=500):
    """Train weights w and bias b via batch gradient descent using PyTorch autograd."""
    X_t = torch.as_tensor(X, dtype=torch.float64)
    y_t = torch.as_tensor(y, dtype=torch.float64).reshape(-1)
    _, n_features = X_t.shape

    w = torch.zeros(n_features, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    cost_history = []

    for _ in range(epochs):
        if w.grad is not None:
            w.grad.zero_()
        if b.grad is not None:
            b.grad.zero_()

        logits = X_t @ w + b
        probs = compute_sigmoid(logits)
        y_clipped = torch.clamp(probs, min=1e-15, max=1.0 - 1e-15)
        loss = torch.mean(-(y_t * torch.log(y_clipped) + (1.0 - y_t) * torch.log(1.0 - y_clipped)))
        cost_history.append(float(loss.item()))

        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad

    return w.detach(), float(b.item()), cost_history


def run_demos():
    """Run all demonstrations using PyTorch tensors and print results."""
    # 1. Sigmoid & derivative demo
    sample_z = torch.tensor([-1000.0, -2.0, 0.0, 2.0, 1000.0], dtype=torch.float64)
    probs = compute_sigmoid(sample_z)
    print("z values:", sample_z)
    print("sigmoid(z):", probs)
    print("derivative a*(1-a):", compute_sigmoid_derivative(probs))

    # 2. Binary cross-entropy cost demo
    y_demo = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64)
    p_confident_right = torch.tensor([0.95, 0.05, 0.90], dtype=torch.float64)
    p_confident_wrong = torch.tensor([0.05, 0.95, 0.10], dtype=torch.float64)
    p_extreme_edge = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    print(f"Cost (confident right): {compute_bce_cost(y_demo, p_confident_right):.4f}")
    print(f"Cost (confident wrong): {compute_bce_cost(y_demo, p_confident_wrong):.4f}")
    print(f"Cost (clipped extreme edge): {compute_bce_cost(y_demo, p_extreme_edge):.4f}")

    # 3. Numerical gradient check via central finite differences (matching NumPy seed=42)
    rng = np.random.default_rng(42)
    X_chk = torch.from_numpy(rng.normal(size=(50, 3))).to(torch.float64)
    y_chk = torch.from_numpy(rng.integers(0, 2, size=50).astype(np.float64)).to(torch.float64)
    w_chk = torch.tensor([0.4, -0.7, 0.2], dtype=torch.float64)
    b_chk = -0.15

    dw_ana, db_ana = compute_gradients(X_chk, y_chk, compute_sigmoid(X_chk @ w_chk + b_chk))
    eps = 1e-6
    dw_num = torch.zeros_like(w_chk)
    for j in range(len(w_chk)):
        wp = w_chk.clone()
        wp[j] += eps
        wm = w_chk.clone()
        wm[j] -= eps
        cp = compute_bce_cost(y_chk, compute_sigmoid(X_chk @ wp + b_chk))
        cm = compute_bce_cost(y_chk, compute_sigmoid(X_chk @ wm + b_chk))
        dw_num[j] = (cp - cm) / (2 * eps)

    cb_p = compute_bce_cost(y_chk, compute_sigmoid(X_chk @ w_chk + (b_chk + eps)))
    cb_m = compute_bce_cost(y_chk, compute_sigmoid(X_chk @ w_chk + (b_chk - eps)))
    db_num = (cb_p - cb_m) / (2 * eps)

    print(f"Max |dw_ana - dw_num|: {torch.max(torch.abs(dw_ana - dw_num)).item():.2e}")
    print(f"|db_ana - db_num|: {abs(db_ana - db_num):.2e}")

    # 4. Thresholding demo
    probs_demo = torch.tensor([0.12, 0.34, 0.52, 0.68, 0.89], dtype=torch.float64)
    for tau in [0.3, 0.5, 0.7]:
        preds_tau = apply_threshold(probs_demo, threshold=tau)
        print(f"Threshold tau={tau:.1f} -> probabilities={probs_demo.numpy()} -> labels={preds_tau.numpy()}")

    # 5. Confusion counts & accuracy demo
    y_eval_true = torch.tensor([1, 0, 1, 1, 0, 0, 1, 0], dtype=torch.int64)
    y_eval_prob = torch.tensor([0.82, 0.25, 0.41, 0.76, 0.33, 0.61, 0.55, 0.10], dtype=torch.float64)
    print("Metrics at threshold 0.5:", evaluate_predictions(y_eval_true, y_eval_prob, threshold=0.5))

    # 6. End-to-end gradient descent training helper demo
    w_fit, b_fit, history = fit_logistic_regression(X_chk, y_chk, lr=0.2, epochs=200)
    print(
        f"Fitted cost: {history[0]:.4f} -> {history[-1]:.4f} | "
        f"w={np.round(w_fit.numpy(), 3)}, b={b_fit:.3f}"
    )


if __name__ == "__main__":
    run_demos()