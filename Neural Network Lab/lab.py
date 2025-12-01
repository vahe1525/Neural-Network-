import pandas as pd
import numpy as np

# -------------------------------
# NORMALIZATION
# -------------------------------
def normalize_data(data):
    data_mean = data.mean()
    data_std = data.std()
    data_scaled = (data - data_mean) / data_std
    return data_scaled, data_mean, data_std


# -------------------------------
# ACTIVATION FUNCTION (ReLU)
# -------------------------------
def relu(x):
    return max(0, x)

def relu_derivative(x):
    return 1 if x > 0 else 0


# -------------------------------
# FORWARD PASS (YOUR STYLE)
# -------------------------------
def forward_pass(X_input, W1, b1, W2, b2):

    num_samples = X_input.shape[0]
    input_size = X_input.shape[1]
    hidden_size = W1.shape[1]

    Y_hat_all = np.zeros((num_samples, 1))
    hidden_all = np.zeros((num_samples, hidden_size))
    z1_all = np.zeros((num_samples, hidden_size))

    for i in range(num_samples):
        x = X_input[i]

        hidden_layer_output = np.zeros(hidden_size)
        z1_vec = np.zeros(hidden_size)

        # ------ Hidden layer ------
        for j in range(hidden_size):
            z1 = 0.0
            for k in range(input_size):
                z1 += x[k] * W1[k, j]
            z1 += b1[0, j]

            a1 = relu(z1)

            z1_vec[j] = z1
            hidden_layer_output[j] = a1

        hidden_all[i] = hidden_layer_output
        z1_all[i] = z1_vec

        # ------ Output layer ------
        z2 = 0.0
        for j in range(hidden_size):
            z2 += hidden_layer_output[j] * W2[j, 0]
        z2 += b2[0, 0]

        Y_hat_all[i, 0] = z2

    return Y_hat_all, hidden_all, z1_all


# -------------------------------
# LOSS FUNCTION (MSE)
# -------------------------------
def calculate_loss(Y_hat_all, Y_actual):
    errors = Y_hat_all[:, 0] - Y_actual
    mse = np.mean(errors ** 2)
    return mse


# -------------------------------
# BACKWARD PASS (YOUR STYLE)
# -------------------------------
def backward_pass(X_input, Y_actual, Y_hat_all, hidden_all, z1_all, W1, b1, W2, b2):

    num_samples = X_input.shape[0]
    input_size = X_input.shape[1]
    hidden_size = W1.shape[1]

    dW1 = np.zeros_like(W1)
    db1 = np.zeros_like(b1)
    dW2 = np.zeros_like(W2)
    db2 = np.zeros_like(b2)

    # Loop over samples
    for i in range(num_samples):
        x = X_input[i]
        hidden = hidden_all[i]
        z1_vec = z1_all[i]

        y_hat = Y_hat_all[i, 0]
        actual = Y_actual[i]

        # ----- Output error -----
        error = y_hat - actual
        dL_dy = 2 * error   # derivative of MSE

        # ----- Gradients for W2, b2 -----
        for j in range(hidden_size):
            dW2[j, 0] += dL_dy * hidden[j]

        db2[0, 0] += dL_dy

        # ----- Hidden layer error -----
        dL_dz1 = np.zeros(hidden_size)

        for j in range(hidden_size):
            dL_da1 = dL_dy * W2[j, 0]
            relu_grad = relu_derivative(z1_vec[j])

            dL_dz1[j] = dL_da1 * relu_grad

        # ----- Gradients for W1, b1 -----
        for j in range(hidden_size):
            for k in range(input_size):
                dW1[k, j] += dL_dz1[j] * x[k]

            db1[0, j] += dL_dz1[j]

    return dW1, db1, dW2, db2


# -------------------------------
# UPDATE WEIGHTS
# -------------------------------
def update_weights(W1, b1, W2, b2, dW1, db1, dW2, db2, lr):
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2
    return W1, b1, W2, b2


# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("data.csv")

Y = df.pop('km_per_Liter').values
X = df.values

X_scaled, X_mean, X_std = normalize_data(df)


# -------------------------------
# INITIAL WEIGHTS
# -------------------------------
input_size = X.shape[1]
hidden_size = 8
output_size = 1

W1 = np.random.uniform(-0.5, 0.5, (input_size, hidden_size))
b1 = np.zeros((1, hidden_size))

W2 = np.random.uniform(-0.5, 0.5, (hidden_size, output_size))
b2 = np.zeros((1, output_size))


# -------------------------------
# TRAINING LOOP
# -------------------------------
lr = 0.001
epochs = 4000

for epoch in range(epochs):

    Y_hat, hidden_out, z1_out = forward_pass(X_scaled.values, W1, b1, W2, b2)
    loss = calculate_loss(Y_hat, Y)

    dW1, db1, dW2, db2 = backward_pass(X_scaled.values, Y, Y_hat, hidden_out, z1_out,
                                       W1, b1, W2, b2)

    W1, b1, W2, b2 = update_weights(W1, b1, W2, b2,
                                    dW1, db1, dW2, db2, lr)

    if epoch % 200 == 0:
        print(f"Epoch {epoch}, Loss = {loss}")



print("\nFINAL PREDICTIONS:")
print(Y_hat[:10])
print("\nREAL VALUES:")
print(Y[:10])

