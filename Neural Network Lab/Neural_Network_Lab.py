import pandas as pd
import numpy as np

def normalize_data(data):    
    data_mean = data.mean()
    data_std = data.std()
    
    data_scaled = (data - data_mean) / data_std
    
    return data_scaled, data_mean, data_std

def relu(x):
    return max(0,x)

def forward_pass(X_input, W1, b1, W2, b2):
    num_samples = X_input.shape[0]     # 15
    input_size = X_input.shape[1]      # 4
    hidden_size = W1.shape[1]           #8

    # Դատարկ զանգված՝ մեր բոլոր 15 կանխատեսումները պահելու համար
    Y_hat_all = np.zeros((num_samples, 1))
    z1_all = np.zeros((num_samples, hidden_size))

    
    hidden_all = np.zeros((num_samples, hidden_size))

    for i in range(num_samples):
        current_x = X_input[i]

        hidden_layer_output = []
        z1_vec = 

        for j in range(hidden_size):
            z1 = 0.0
            for k in range(input_size):
                
                # (k-րդ մուտք * k-րդ մուտքից j-րդ նեյրոն գնացող կշիռ)
                z1 += current_x[k] * W1[k, j]
            
            # Հիմա ավելացնում ենք այս j-րդ նեյրոնի անձնական կողմնակալությունը (bias)։
            z1 += b1[0, j]

            a1 = relu(z1)

            hidden_layer_output.append(a1)

        z2 = 0.0

        for j in range(hidden_size):
            z2 += hidden_layer_output[j] * W2[j, 0]

        hidden_all[i] = hidden_layer_output

        z2 += b2[0, 0]

        y_hat = z2

        Y_hat_all[i] = y_hat

    return Y_hat_all, hidden_all
    

def calculate_loss(Y_hat_all, Y_actual_all):
    
    error_list = []
    num_samples = len(Y_actual_all) # 15
    total_squared_error = 0.0
    
    for i in range(num_samples):
        
        prediction = Y_hat_all[i, 0] 
        
        actual = Y_actual_all[i]
        
        error = prediction - actual
        
        total_squared_error += error ** 2
        error_list.append(error ** 2)
        
    mean_loss = total_squared_error / num_samples
    
    return mean_loss, error_list

def backward_pass(X_input, Y_actual, Y_hat_all, hidden_all, z1_all, W1, b1, W2, b2):

    num_samples = X_input.shape[0]
    input_size = X_input.shape[1]
    hidden_size = W1.shape[1]

    # Initialize gradients
    dW1 = np.zeros_like(W1)
    db1 = np.zeros_like(b1)
    dW2 = np.zeros_like(W2)
    db2 = np.zeros_like(b2)

    # Loop through samples (Full Batch – sum gradients)
    for i in range(num_samples):
        x = X_input[i]
        hidden = hidden_all[i]
        z1_vec = z1_all[i]

        y_hat = Y_hat_all[i, 0]
        actual = Y_actual[i]

        # ----- Output layer error -----
        error = y_hat - actual
        dL_dy = 2 * error                 # derivative of MSE

        # Gradients for W2 and b2
        for j in range(hidden_size):
            dW2[j, 0] += dL_dy * hidden[j]

        db2[0, 0] += dL_dy

        # ----- Hidden layer error -----
        dL_dz1 = np.zeros(hidden_size)
        for j in range(hidden_size):
            dL_da1 = dL_dy * W2[j, 0]
            relu_grad = relu_derivative(z1_vec[j])
            dL_dz1[j] = dL_da1 * relu_grad

        # Gradients for W1 and b1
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


df = pd.read_csv('data.csv')
print(df.head())

Y = df.pop('km_per_Liter')
print(Y.head())
X = df
print(X.head())

X_scaled, X_mean, X_std = normalize_data(X)
print(X_scaled.head())

input_size = X.shape[1]  # Number of features
hidden_size = 8        # Number of neurons in the hidden layer
output_size = 1       # Single output for regression

print("Սկզբնավորում ենք կշիռները Uniform(-0.5, 0.5) միջակայքում։")
W1 = np.random.uniform(-0.5, 0.5, (input_size, hidden_size))
W2 = np.random.uniform(-0.5, 0.5, (hidden_size, output_size))
b1 = np.zeros((1, hidden_size))
b2 = np.zeros((1, output_size))

lr = 0.001
epochs = 2000

# Կատարում ենք Առաջ Տարածում (Գուշակություն)
Y_hat, hidden_out = forward_pass(X_scaled.values, W1, b1, W2, b2)
initial_loss, individual_errors = calculate_loss(Y_hat, Y)


print("--- Անհատական Սխալները (Prediction - Actual) ---")
print(np.round(individual_errors, 2))

print("\n--- Ամփոփում ---")
print("Առաջին 5 իրական պատասխանները:")
print(Y.head().values)

print("\nԱռաջին 5 կանխատեսումները (Y_hat):")
print(Y_hat[:5].round(2))