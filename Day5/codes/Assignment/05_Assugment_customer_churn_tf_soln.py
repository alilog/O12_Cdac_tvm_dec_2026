"""
Reference Solution: Shallow Neural Network for Customer Churn Prediction (TensorFlow)

Predicts binary churn (1.0 = Churned, 0.0 = Retained) from 24 explicit records
of monthly spend (INR) and quarterly support tickets using a 1-hidden-layer
TensorFlow / Keras neural network.
"""


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.keras.utils.set_random_seed(42)

# 24 explicit records: [monthly_spend_inr, support_tickets]
rows = [
    [4500.0, 0.0], [5200.0, 0.0], [4800.0, 1.0], [6000.0, 0.0], [5500.0, 1.0], [6200.0, 1.0],
    [4100.0, 1.0], [5800.0, 0.0], [4300.0, 2.0], [5100.0, 1.0], [3900.0, 2.0], [4700.0, 2.0],
    [2200.0, 4.0], [1800.0, 5.0], [2600.0, 3.0], [1500.0, 6.0], [2400.0, 4.0], [1900.0, 5.0],
    [2800.0, 3.0], [1400.0, 6.0], [2100.0, 5.0], [1700.0, 5.0], [2500.0, 4.0], [1200.0, 7.0],
]

# Target labels: 1.0 = Churned, 0.0 = Retained
labels = [
    [0.0], [0.0], [0.0], [0.0], [0.0], [0.0],
    [0.0], [0.0], [0.0], [0.0], [0.0], [0.0],
    [1.0], [1.0], [1.0], [1.0], [1.0], [1.0],
    [1.0], [1.0], [1.0], [1.0], [1.0], [1.0],
]

X = tf.constant(rows, dtype=tf.float32)
Y = tf.constant(labels, dtype=tf.float32)

# 1. Standardize X along axis=0 so both features have mean ~0 and std ~1
mean = tf.reduce_mean(X, axis=0, keepdims=True)
std = tf.math.reduce_std(X, axis=0, keepdims=True) + 1e-8
X_scaled = (X - mean) / std

# 2. Shallow neural network: 2 inputs -> 8 hidden units (ReLU) -> 1 output logit
model = keras.Sequential(
    [
        layers.Input(shape=(2,)),
        layers.Dense(8, activation="relu", name="hidden_relu"),
        layers.Dense(1, activation=None, name="output_logit"),
    ]
)

# 3. Loss and optimizer setup
loss_fn = keras.losses.BinaryCrossentropy(from_logits=True)
optimizer = keras.optimizers.Adam(learning_rate=0.05)
acc_metric = keras.metrics.BinaryAccuracy(threshold=0.0)

# 4. Training loop using GradientTape
epochs = 400
for epoch in range(1, epochs + 1):
    with tf.GradientTape() as tape:
        logits = model(X_scaled, training=True)
        loss = loss_fn(Y, logits)

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    if epoch % 100 == 0 or epoch == 1:
        acc_metric.reset_state()
        acc_metric.update_state(Y, logits)
        acc_val = float(acc_metric.result().numpy())
        print(f"Epoch {epoch:3d} | Loss: {float(loss.numpy()):.4f} | Train Acc: {acc_val * 100:.1f}%")

# 5. Inference on unseen customer records: [monthly_spend_inr, support_tickets]
new_customers = tf.constant(
    [
        [5000.0, 1.0],
        [1850.0, 5.0],
    ],
    dtype=tf.float32,
)

new_customers_scaled = (new_customers - mean) / std
test_logits = model(new_customers_scaled, training=False)
test_probs = tf.nn.sigmoid(test_logits)
test_preds = tf.cast(test_probs >= 0.5, tf.int32)

print("\nNew customer predictions:")
for raw, prob, pred in zip(new_customers, test_probs, test_preds):
    status = "Churned" if int(pred.numpy()[0]) == 1 else "Retained"
    print(
        f"Spend=INR {float(raw[0].numpy()):.0f}, Tickets={float(raw[1].numpy()):.0f} -> "
        f"Churn Prob={float(prob.numpy()[0]):.3f}, Pred={status}"
    )