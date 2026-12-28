#!/usr/bin/env python
# coding: utf-8

# # End-of-Term Assignment – Neural Networks
# ## Multiclass handwritten-digit classification with TensorFlow
# ### Version B: random (non-stratified) 70 / 30 train / test split
# 
# This is a copy of `NN_End_of_Term_Solution.ipynb`. The only code change is in Section 2: the data is split with a plain random shuffle into 70% train and 30% test, instead of a stratified 80 / 10 / 10 split. The validation set is carved out of the 70% training share. All results and discussion below are from this version. All hyperparameters are set in one configuration cell (Section 0), and the written discussion quotes the results for its default values.
# 
# **Dataset.** `data/X.npy` and `data/y.npy` are a 5,000-image subset of the **MNIST** handwritten-digit database, downsampled to **20×20 grayscale** pixels. Each image is unrolled into a 400-element row vector, so `X` has shape `(5000, 400)` and `y` holds labels 0–9 (500 examples per digit).
# 
# **Goal.** Train a neural network that takes the 400 pixel values and outputs one of 10 classes (digits 0–9).
# 
# The notebook follows the brief section by section:
# 
# | Part | Topic | Where |
# |---|---|---|
# | a | NN architecture | Section 3 |
# | b | Extracting weights & biases | Section 4 |
# | c | Compilation, loss, optimizer | Section 5 |
# | d | Training convergence | Section 6 |
# | e | Inference / prediction | Section 7 |
# | f | Prediction accuracy | Section 8 |
# | g | Reducing overfitting | Section 9 |
# | h | Commented code | throughout |

# ## 0. Configuration
# All hyperparameters are set here and used throughout the notebook. Change a value and re-run all cells. The printed outputs and graphs update automatically, but the written discussion quotes the results for these defaults.
# 
# * `HIDDEN_UNITS` is a list with one entry per hidden layer. For example, `[64, 32, 16]` builds three hidden layers.

# In[1]:


# ===============================================================
# CONFIGURATION: every hyperparameter is defined here
# ===============================================================

# --- Reproducibility and data ---
SEED      = 1234        # random seed for NumPy, TensorFlow and the data split
DATA_DIR  = "data"      # folder holding X.npy and y.npy
TEST_FRAC = 0.3         # share of all images held out as the test set (70 / 30 split)
VAL_FRAC  = 0.1         # share of the training part held back for validation

# --- Input and output ---
IMG_SIDE    = 20                  # images are IMG_SIDE x IMG_SIDE pixels
INPUT_SIZE  = IMG_SIDE * IMG_SIDE # 400 inputs, one per pixel
NUM_CLASSES = 10                  # digits 0-9

# --- Architecture ---
HIDDEN_UNITS      = [25, 15]   # units per hidden layer; add or remove entries to change depth
HIDDEN_ACTIVATION = "relu"     # activation of every hidden layer

# --- Training ---
LEARNING_RATE = 0.001   # Adam step size
EPOCHS        = 40      # passes over the training set (baseline model)
BATCH_SIZE    = 32      # images per weight update

# --- Regularised model (part g) ---
L2_LAMBDA      = 1e-3   # L2 weight-decay strength
DROPOUT_RATE   = 0.2    # share of hidden outputs dropped during training
ES_PATIENCE    = 10     # epochs without val-loss improvement before early stopping
MAX_EPOCHS_REG = 150    # upper limit on epochs; early stopping usually ends sooner

# --- Display ---
SAMPLE_INDEX   = 1015   # image used for the single-image inference demo
N_WEIGHT_PLOTS = 16     # how many first-layer neurons to visualise

# Architecture as a string for titles, e.g. "400-25-15-10"
ARCH = "-".join(str(n) for n in [INPUT_SIZE, *HIDDEN_UNITS, NUM_CLASSES])
print("Architecture:", ARCH)


# In[2]:


# ---------------------------------------------------------------
# Google Colab only: mount Drive and move into the assignment folder.
# Uncomment these lines when running on Colab.
# ---------------------------------------------------------------
# from google.colab import drive
# drive.mount('/content/gdrive')
# %cd /content/gdrive/MyDrive/<your-folder>/L4 C2 W2 Task


# ## 1. Packages

# In[3]:


import numpy as np                      # numerical arrays
import matplotlib.pyplot as plt         # plotting
import tensorflow as tf                 # deep-learning framework
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras import regularizers

import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)   # hide TF info messages
np.set_printoptions(precision=2)

# Fix random seeds (SEED from the configuration cell) so results are reproducible
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.keras.utils.set_random_seed(SEED)

print("TensorFlow version:", tf.__version__)


# ## 2. Load and explore the data

# In[4]:


# Load the pre-processed MNIST subset (20x20 images unrolled into 400 features)
X = np.load(f"{DATA_DIR}/X.npy")      # shape (5000, 400): one image per row
y = np.load(f"{DATA_DIR}/y.npy")      # shape (5000, 1):   digit label 0-9

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Pixel value range: [%.2f, %.2f]" % (X.min(), X.max()))
assert X.shape[1] == INPUT_SIZE, "INPUT_SIZE in the config does not match the data"

# Check the class balance: count how many examples of each digit there are
digits, counts = np.unique(y, return_counts=True)
print("Examples per digit:", dict(zip(digits.tolist(), counts.tolist())))


# In[5]:


# Show 64 random training images with their labels (Fig. 1 in the brief)
fig, axes = plt.subplots(8, 8, figsize=(6, 6))
for ax in axes.flat:
    i = np.random.randint(X.shape[0])
    # The data was unrolled column-wise, so reshape to 20x20 and transpose
    ax.imshow(X[i].reshape(IMG_SIDE, IMG_SIDE).T, cmap="gray")
    ax.set_title(int(y[i, 0]), fontsize=9)
    ax.set_axis_off()
fig.suptitle("Sample images with labels", fontsize=13)
plt.tight_layout()
plt.show()


# ### Train / validation / test split
# The original lab trains and scores on all 5,000 images. That measures how well the network memorises the data, not how well it generalises. Here the data is shuffled once and cut with a **simple random 70 / 30 split**. Unlike a stratified split, the digits are not forced to have the same share in each set, so the per-digit counts vary by chance (shown below):
# 
# * **Training share (70% = 3,500)**, which is split again:
#   * **Train (3,150)**: used to fit the weights
#   * **Validation (10% of the training share = 350)**: held back from fitting and used to monitor convergence and overfitting during training
# * **Test (30% = 1,500)**: never seen during training, used only once at the end to estimate real-world accuracy

# In[6]:


def random_split(X, y, test_frac=TEST_FRAC, val_frac=VAL_FRAC, seed=SEED):
    # Step 1: shuffle all indices once and cut off test_frac for testing (default 70 / 30).
    # No stratification: each digit's share per subset depends on the shuffle.
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_te = int(len(X) * test_frac)
    te, tr = idx[:n_te], idx[n_te:]
    # Step 2: hold back val_frac of the training part for validation.
    # The test set is never touched until the final evaluation.
    n_va = int(len(tr) * val_frac)
    va, tr = tr[:n_va], tr[n_va:]
    return X[tr], y[tr], X[va], y[va], X[te], y[te]

X_train, y_train, X_val, y_val, X_test, y_test = random_split(X, y)
print("Train:", X_train.shape, " Val:", X_val.shape, " Test:", X_test.shape)

# Per-digit counts in each subset, to show the imbalance a random split introduces
for name, ys in (("Train", y_train), ("Val", y_val), ("Test", y_test)):
    print(f"{name:5s}", np.bincount(ys[:, 0], minlength=10))


# ## 3. (a) Neural-network architecture
# 
# A fully connected (dense) feed-forward network. The hidden layers come from `HIDDEN_UNITS` in the configuration cell: one `Dense` layer per list entry, so the depth and the width can both be changed there. With the default `HIDDEN_UNITS = [25, 15]` the network has **three layers**:
# 
# | Layer | Units | Activation | Input → Output | Parameters |
# |---|---|---|---|---|
# | Input | n/a | n/a | 400 pixels | 0 |
# | L1 (hidden) | 25 | ReLU | 400 → 25 | 400×25 + 25 = **10,025** |
# | L2 (hidden) | 15 | ReLU | 25 → 15 | 25×15 + 15 = **390** |
# | L3 (output) | 10 | Linear | 15 → 10 | 15×10 + 10 = **160** |
# | **Total** | | | | **10,575** |
# 
# * **`Input(shape=(400,))`** tells Keras each sample is a 400-element vector. Keras can then build the layers and allocate weights immediately.
# * **ReLU** ($a=\max(0,z)$) in the hidden layers adds the non-linearity that lets the network learn complex decision boundaries. It is also cheap to compute and avoids the vanishing gradients that sigmoid suffers from.
# * The **output layer has 10 units**, one per digit. It uses a **linear** activation, so it outputs raw scores (*logits*) $z_0,\dots,z_9$. Softmax is **not** placed inside the model. It is applied inside the loss (`from_logits=True`, see part c), which is numerically more stable. At inference time softmax converts the logits to probabilities:
# $$a_j = \frac{e^{z_j}}{\sum_{k=0}^{9} e^{z_k}}$$
# 
# The code below implements this architecture.

# In[7]:


def build_model(hidden_units=HIDDEN_UNITS, name="my_model"):
    # Build an INPUT_SIZE -> hidden_units -> NUM_CLASSES network from the config.
    layers = [Input(shape=(INPUT_SIZE,))]                  # 20x20 image = 400 inputs
    for i, units in enumerate(hidden_units, start=1):      # one hidden layer per list entry
        layers.append(Dense(units, activation=HIDDEN_ACTIVATION, name=f"L{i}"))
    out_name = f"L{len(hidden_units) + 1}"
    layers.append(Dense(NUM_CLASSES, activation="linear", name=out_name))  # output: logits
    return Sequential(layers, name=name)

tf.random.set_seed(SEED)
model = build_model()
model.summary()   # prints the layers, output shapes and parameter counts


# ## 4. (b) Extracting weights and biases
# 
# Each `Dense` layer stores a weight matrix $W$ (shape *inputs × units*) and a bias vector $b$ (shape *units*). A layer computes $a = g(XW + b)$.
# 
# They can be accessed in several ways:
# 1. `model.layers` returns the list of layer objects.
# 2. `layer.get_weights()` returns `[W, b]` as NumPy arrays.
# 3. `model.get_weights()` returns all arrays of the model in order `[W1, b1, W2, b2, W3, b3]`.
# 4. `layer.set_weights([W, b])` writes values back. This is useful for loading or checking a model.
# 
# Before training, the weights are randomly initialised (Glorot-uniform) and the biases are zero. The cell below reads them back after training, in part d.

# In[8]:


# get_weights() returns [kernel W, bias b] for each Dense layer.
# Loop over model.layers so this works for any number of hidden layers.
for k, layer in enumerate(model.layers, start=1):
    W, b = layer.get_weights()
    print(f"W{k} shape = {W.shape}, b{k} shape = {b.shape}")

# Weights and biases of the first hidden layer, used again after training
W1, b1 = model.layers[0].get_weights()

# Alternative: every parameter array of the model in a single list
all_params = model.get_weights()
print("Number of arrays from model.get_weights():", len(all_params))
print("Total parameters:", sum(p.size for p in all_params))

# Before training the biases are zero (Keras default initialiser)
print("b1 before training (first 5):", b1[:5])


# ## 5. (c) Compiling the model: loss and optimizer
# 
# `model.compile()` configures the model for training:
# 
# * **Loss: `SparseCategoricalCrossentropy(from_logits=True)`**
#   * *Categorical cross-entropy* is the standard loss for multiclass classification: $L = -\log(a_{y})$, the negative log-probability assigned to the true class.
#   * *Sparse* means the labels are integers (0–9) rather than one-hot vectors, which matches our `y`.
#   * `from_logits=True` tells TensorFlow the model outputs raw logits. TF then fuses softmax and log into one numerically stable operation, which avoids overflow and underflow from computing `exp` and then `log` separately.
# * **Optimizer: Adam (`learning_rate=LEARNING_RATE`, default 0.001)**. Adam (Adaptive Moment Estimation) is gradient descent with momentum plus a per-parameter adaptive learning rate. It speeds up when gradients point steadily in one direction and slows down when they oscillate. It usually converges much faster than plain gradient descent and needs little tuning.
# * **Metric: `accuracy`**. This is only reported during training. Keras takes the argmax of the logits and compares it with the label. It does not affect the optimisation.

# In[9]:


model.compile(
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),  # softmax + CE in one stable step
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),       # adaptive gradient descent
    metrics=["accuracy"],                                                  # reported, not optimised
)


# ## 6. (d) Training and convergence
# 
# `model.fit()` runs gradient descent with back-propagation:
# * `epochs=EPOCHS` (default 40): the whole training set is passed through the network 40 times.
# * `batch_size=BATCH_SIZE` (default 32) gives 3,150 / 32 ≈ **99 weight updates per epoch** (the last batch is smaller).
# * `validation_data` is evaluated at the end of each epoch but never used to update weights. It shows whether the model generalises.
# 
# `fit()` returns a `History` object. `history.history` holds the loss and accuracy for every epoch, which we plot to judge convergence.

# In[10]:


history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),   # monitor generalisation each epoch
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=2,                        # one line per epoch
)


# In[11]:


def plot_history(history, title):
    # Plot training vs validation loss and accuracy per epoch.
    h = history.history
    epochs = np.arange(1, len(h["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, h["loss"], label="train")
    ax1.plot(epochs, h["val_loss"], label="validation")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("loss"); ax1.set_title("Loss (cross-entropy)")
    ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(epochs, h["accuracy"], label="train")
    ax2.plot(epochs, h["val_accuracy"], label="validation")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("accuracy"); ax2.set_title("Accuracy")
    ax2.legend(); ax2.grid(alpha=0.3)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()

plot_history(history, f"Baseline model ({ARCH})")

h = history.history
print(f"Epoch  1: train loss {h['loss'][0]:.3f}, val loss {h['val_loss'][0]:.3f}")
print(f"Epoch {len(h['loss'])}: train loss {h['loss'][-1]:.3f}, val loss {h['val_loss'][-1]:.3f}")
print(f"Lowest val loss {min(h['val_loss']):.3f} at epoch {int(np.argmin(h['val_loss'])) + 1}")


# In[12]:


# Read the weights again after training to show they have been learned
W1, b1 = model.layers[0].get_weights()
print("b1 after training (first 5):", b1[:5])

# Show what the first hidden units of L1 respond to: each column of W1 is a 20x20 'template'
n_show = min(N_WEIGHT_PLOTS, HIDDEN_UNITS[0])
n_cols = int(np.ceil(n_show / 2))
fig, axes = plt.subplots(2, n_cols, figsize=(1.25 * n_cols, 3), squeeze=False)
for k, ax in enumerate(axes.flat):
    ax.set_axis_off()
    if k < n_show:
        ax.imshow(W1[:, k].reshape(IMG_SIDE, IMG_SIDE).T, cmap="RdBu")
        ax.set_title(f"unit {k}", fontsize=8)
fig.suptitle(f"Learned weights of the first {n_show} neurons in layer L1")
plt.tight_layout(); plt.show()


# ### Convergence discussion
# * **The training loss falls quickly and monotonically**: from 1.88 at epoch 1 to about 0.24 by epoch 10 and **0.040 at epoch 40**. Training accuracy rises from 39% to 99.5%. The optimiser has converged on the training data, and the curve flattens because the gradients get small.
# * **The validation loss reaches its minimum of about 0.283 at epoch 27**, then **slowly rises** to 0.303 by epoch 40, while the training loss keeps falling. Validation accuracy plateaus at about 92–93% from roughly epoch 18.
# * This divergence is the classic sign of **overfitting**: after about 25–30 epochs the network memorises training images instead of learning patterns that generalise. Training for 40 epochs is therefore more than needed. Early stopping near epoch 27 would give an equally good model (see part g).
# * After training the biases are no longer zero, and the columns of $W_1$ show stroke-like patterns. Each first-layer neuron has learned to detect a particular part of a digit.

# ## 7. (e) Inference: using the model to predict
# 
# 1. `model.predict(x)` runs a forward pass. Input must be 2-D (`(m, 400)`), so a single image is reshaped to `(1, 400)`.
# 2. The output is 10 **logits**. Because the output layer is linear, they are not probabilities.
# 3. `tf.nn.softmax(logits)` converts them into a probability distribution that sums to 1.
# 4. `np.argmax(...)` picks the most likely digit. Softmax is monotonic, so argmax on the logits gives the same class. Softmax is only needed when you want the confidence.

# In[13]:


# --- Single image: SAMPLE_INDEX (default 1015, a '2' as in the original lab) ---
sample_image = X[SAMPLE_INDEX]
plt.figure(figsize=(1.5, 1.5))
plt.imshow(sample_image.reshape(IMG_SIDE, IMG_SIDE).T, cmap="gray"); plt.axis("off"); plt.show()

logits = model.predict(sample_image.reshape(1, INPUT_SIZE), verbose=0)   # forward pass -> logits
probs = tf.nn.softmax(logits).numpy()                                    # logits -> probabilities
yhat = np.argmax(probs)                                                  # most likely class

print("Logits:       ", logits)
print("Probabilities:", probs)
print(f"Sum of probabilities: {probs.sum():.3f}")
print(f"Predicted digit: {yhat}  (confidence {probs[0, yhat]:.1%}),  true label: {y[SAMPLE_INDEX, 0]}")


# In[14]:


# --- Batch inference on the whole test set ---
test_logits = model.predict(X_test, verbose=0)            # (n_test, NUM_CLASSES)
test_probs  = tf.nn.softmax(test_logits).numpy()
y_pred      = np.argmax(test_probs, axis=1)               # predicted class per row

# Plot 64 test images titled "true,predicted" (red = mistake)
fig, axes = plt.subplots(8, 8, figsize=(6, 6.4))
for k, ax in enumerate(axes.flat):
    ax.imshow(X_test[k].reshape(IMG_SIDE, IMG_SIDE).T, cmap="gray")
    ok = y_pred[k] == y_test[k, 0]
    ax.set_title(f"{y_test[k,0]},{y_pred[k]}", fontsize=9, color="black" if ok else "red")
    ax.set_axis_off()
fig.suptitle("Test images: label, prediction", fontsize=13)
plt.tight_layout(); plt.show()


# ## 8. (f) Prediction accuracy
# 
# Accuracy = correctly classified images / total images. It is computed on all three subsets. The **test accuracy** is the honest estimate of performance on unseen digits. Training accuracy is optimistic because the network has seen those images.

# In[15]:


def accuracy(model, X, y):
    # Fraction of samples whose argmax prediction equals the true label.
    pred = np.argmax(model.predict(X, verbose=0), axis=1)
    return np.mean(pred == y[:, 0])

acc_train = accuracy(model, X_train, y_train)
acc_val   = accuracy(model, X_val,   y_val)
acc_test  = accuracy(model, X_test,  y_test)
n_err = int(np.sum(y_pred != y_test[:, 0]))

print(f"Train accuracy:      {acc_train:.2%}")
print(f"Validation accuracy: {acc_val:.2%}")
print(f"Test accuracy:       {acc_test:.2%}  ({n_err} errors out of {len(y_test)})")

# Keras' built-in evaluate() gives the same number (and the loss)
test_loss, test_acc_keras = model.evaluate(X_test, y_test, verbose=0)
print(f"model.evaluate on test -> loss {test_loss:.3f}, accuracy {test_acc_keras:.2%}")


# In[16]:


# Confusion matrix: rows = true digit, columns = predicted digit
cm = tf.math.confusion_matrix(y_test[:, 0], y_pred, num_classes=NUM_CLASSES).numpy()

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
ax.set_xlabel("Predicted digit"); ax.set_ylabel("True digit")
ax.set_title("Confusion matrix (test set)")
plt.colorbar(im); plt.tight_layout(); plt.show()

# Per-digit accuracy shows which digits are hardest
per_class = cm.diagonal() / cm.sum(axis=1)
for d in range(NUM_CLASSES):
    print(f"digit {d}: {per_class[d]:.0%}")


# In[17]:


# Display the misclassified test images
wrong = np.where(y_pred != y_test[:, 0])[0]
n = min(len(wrong), 16)
if n:
    fig, axes = plt.subplots(1, n, figsize=(1.2 * n, 1.6), squeeze=False)
    for ax, k in zip(axes[0], wrong[:n]):
        ax.imshow(X_test[k].reshape(IMG_SIDE, IMG_SIDE).T, cmap="gray")
        ax.set_title(f"{y_test[k,0]}→{y_pred[k]}", fontsize=9, color="red")
        ax.set_axis_off()
    fig.suptitle("Misclassified test images (true→predicted)")
    plt.tight_layout(); plt.show()


# ### Accuracy discussion
# | Subset | Accuracy |
# |---|---|
# | Train (3,150) | **99.59%** |
# | Validation (350) | **92.29%** |
# | Test (1,500) | **91.87%** (122 errors) |
# 
# * The **estimated prediction accuracy on unseen digits is about 92%**. Validation and test agree within half a point. The 1,500-image test set makes this estimate much steadier than a 500-image one: one image is worth only 0.07 points.
# * The original lab reports "34 errors out of 5000" (about 99.3%). That figure is measured on the same data the model was trained on, so it greatly overstates real performance. The 7.7-point gap between training and test accuracy confirms the overfitting seen in part d.
# * The confusion matrix shows that **2s and 5s are hardest (87%)**. The typical confusions are 2→8/3, 7→9, 4→9, 5→4 and 8→3, which share strokes at this low 20×20 resolution. 0 and 6 are recognised best (97%).
# * **Effect of the random split.** The test set holds between 141 eights and 169 ones (it would be exactly 150 of each with stratification). Because the test set is larger, this imbalance is small in relative terms, so the per-digit accuracies are still reasonably reliable.
# * The single-image demo in part e (index 1015) falls in the test set in this split, so the model never saw it during training. It still predicts it correctly as a '2' with 89% confidence, with 7 as the runner-up (10%).

# ## 9. (g) Techniques to reduce overfitting
# 
# **Overfitting** means the network fits the training data, including its noise, better than it generalises. It shows up as a gap between training and validation/test accuracy, or as a validation loss that rises while the training loss keeps falling.
# 
# Techniques:
# 1. **L2 regularisation (weight decay)** adds $\frac{\lambda}{2m}\sum w^2$ to the loss, which penalises large weights and gives a smoother decision function. In Keras: `Dense(..., kernel_regularizer=regularizers.l2(λ))`.
# 2. **Dropout** randomly switches off a fraction of neurons during each training step. The network cannot rely on any single neuron, so this acts like averaging many sub-networks. In Keras: `Dropout(rate)` layer. It is disabled automatically at inference.
# 3. **Early stopping** monitors validation loss and stops when it no longer improves, then restores the best weights. In Keras: `callbacks.EarlyStopping(restore_best_weights=True)`.
# 4. **More data / data augmentation** means small random shifts, rotations and zooms of the digits. The full 70,000-image MNIST set could also be used.
# 5. **Smaller model capacity** means fewer layers or units, so the network cannot memorise.
# 6. **Batch normalisation** stabilises training and has a mild regularising effect.
# 7. **Cross-validation** (k-fold) gives a more reliable estimate when data is limited and helps tune λ or dropout rate.
# 
# Techniques 1–3 are combined below and compared with the baseline.

# In[18]:


def build_regularised_model(hidden_units=HIDDEN_UNITS, l2=L2_LAMBDA, drop=DROPOUT_RATE):
    # Same architecture as build_model() + L2 weight decay + Dropout after each hidden layer.
    layers = [Input(shape=(INPUT_SIZE,))]
    for i, units in enumerate(hidden_units, start=1):
        layers.append(Dense(units, activation=HIDDEN_ACTIVATION,
                            kernel_regularizer=regularizers.l2(l2), name=f"L{i}"))
        layers.append(Dropout(drop))                       # drop a share of outputs while training
    layers.append(Dense(NUM_CLASSES, activation="linear", name=f"L{len(hidden_units) + 1}"))  # logits
    return Sequential(layers, name="regularised_model")

tf.keras.utils.set_random_seed(SEED)
reg_model = build_regularised_model()
reg_model.compile(
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    metrics=["accuracy"],
)

# Stop when validation loss has not improved for ES_PATIENCE epochs; keep the best weights
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=ES_PATIENCE, restore_best_weights=True
)

reg_history = reg_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=MAX_EPOCHS_REG,      # upper limit; early stopping usually ends sooner
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=0,
)
print("Epochs actually run:", len(reg_history.history["loss"]))
plot_history(reg_history, f"Regularised model ({ARCH}, L2 + Dropout + Early stopping)")


# In[19]:


# Compare baseline vs regularised model
rows = [
    ("Baseline",    model),
    ("Regularised", reg_model),
]
print(f"{'Model':<12} {'Train':>8} {'Val':>8} {'Test':>8} {'Train-Test gap':>15}")
for name, m in rows:
    tr, va, te = accuracy(m, X_train, y_train), accuracy(m, X_val, y_val), accuracy(m, X_test, y_test)
    print(f"{name:<12} {tr:>8.2%} {va:>8.2%} {te:>8.2%} {tr - te:>15.2%}")


# ### Result of regularisation
# | Model | Train | Val | Test | Train–test gap |
# |---|---|---|---|---|
# | Baseline | 99.59% | 92.29% | **91.87%** | 7.7 pts |
# | L2 + Dropout + Early stopping | 96.95% | 90.86% | 91.20% | **5.8 pts** |
# 
# Regularisation **narrowed the generalisation gap by about 2 points**, so the model memorises less. In this split it **did not raise test accuracy**: the regularised model is 0.7 points lower (10 more errors out of 1,500). The smaller gap comes mostly from lower training accuracy, not from better test accuracy. Two likely reasons:
# * The training set is now smaller (3,150 images instead of 4,000), and L2 + Dropout reduce the effective capacity of an already small network. That leans towards underfitting.
# * Early stopping relies on a 350-image validation set, which is noisy: one image is worth 0.29 points. It ran 46 epochs and kept the weights from the epoch with the lowest validation loss, which may not be the epoch that generalises best.
# 
# Tuning the strengths (e.g. a smaller L2 factor or dropout rate, chosen on validation accuracy) would likely recover the gain. More gains are likely from data augmentation or the full MNIST dataset, and a convolutional network (CNN) is the standard next step for image data.

# ## 10. (h) Commented code and conclusion
# 
# Every code cell above is commented to explain what each line does and why. A plain `.py` export of this notebook, `NN_End_of_Term_Solution_RandomSplit.py`, is provided alongside it.
# 
# **Summary**
# * A 400-25-15-10 dense network (ReLU hidden layers, linear output with softmax applied in the loss) with 10,575 parameters was trained with Adam and sparse categorical cross-entropy.
# * Training converged within about 25–30 epochs. Beyond that it overfits: training loss keeps falling while validation loss rises.
# * **Test accuracy is about 92%** on 1,500 held-out images, for both the baseline (91.9%) and the regularised model (91.2%). Regularisation narrowed the train–test gap but did not improve test accuracy in this split. The often-quoted ~99% is training accuracy and is not a fair estimate.
# * With a random 70 / 30 split instead of a stratified one, overall accuracy stays in the same range. The per-digit counts in each subset are unequal, but the larger 1,500-image test set keeps the imbalance small and gives a steadier accuracy estimate.
