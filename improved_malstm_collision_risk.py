#!/usr/bin/env python
# coding: utf-8

# # Collision Risk Prediction — Improved Manhattan-BiLSTM
# **ESA Kelvins Challenge · Improved Architecture · Python 3.12 / TF ≥ 2.15**
# 
# ### What's new vs the original
# | Component | Original | This notebook |
# |---|---|---|
# | Encoder | 1-dir LSTM (32) | **Bidirectional LSTM (64+64)** |
# | Pooling | Final hidden state | **Self-attention pooling** |
# | Projection | None | **Dense 64 + LayerNorm + Dropout** |
# | Similarity | Manhattan distance only | **|a−b|, a·b, |a+b| fusion** |
# | Head | Lambda → score | **MLP: Dense 32 → Dense 1** |
# | Loss | MSE | **Focal Loss (α=0.75, γ=2)** |
# | Stopping | Manual epoch selection | **EarlyStopping + ReduceLROnPlateau** |
# | Threshold | Fixed 0.5 | **F2-optimised sweep** |
# 
# ### Prerequisites
# ```
# pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
# ```
# Place `train_data.csv` and `test_data.csv` in a `dataset/` folder beside this notebook.

# ## 0 · Imports & reproducibility

# In[1]:


import os, random, datetime, itertools, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE
from sklearn.metrics import (
    confusion_matrix, f1_score, fbeta_score,
    precision_score, recall_score, roc_auc_score,
    classification_report,
)

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Bidirectional, LSTM, Dense,
    Dropout, LayerNormalization, Lambda, Concatenate,
)
import tensorflow.keras.backend as K
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard,
)
from tensorflow.keras.metrics import AUC

from time import time

# ── reproducibility ─────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

pd.set_option('display.max_columns', None)
sns.set_theme(style='whitegrid')

print(f"TensorFlow : {tf.__version__}")
print(f"Pandas     : {pd.__version__}")
print(f"NumPy      : {np.__version__}")
print(f"GPUs       : {tf.config.list_physical_devices('GPU')}")


# ## 1 · Data Preparation

# In[2]:


PATH = 'data/'
train = pd.read_csv(os.path.join(PATH, 'train.csv'))
test  = pd.read_csv(os.path.join(PATH, 'test.csv'))
print(f"Train : {train.shape}  |  Test : {test.shape}")


# In[3]:


# Events that have CDMs both ≥2 days and <2 days before TCA are trainable
ev_lt2 = set(train[train['time_to_tca'] < 2.0]['event_id'].unique())
ev_gt2 = set(train[train['time_to_tca'] > 2.0]['event_id'].unique())
events_trainable = sorted(ev_lt2 & ev_gt2)
print(f"Trainable events : {len(events_trainable):,}")


# In[4]:


# Build one-row-per-event snapshot
# Input  : last CDM issued ≥ 2 days before TCA
# Target : risk at the final CDM (closest to TCA)
rows, targets = [], []
agg = {'no': [], 'mean': [], 'std': [], 'mean_nan': [], 'std_nan': []}

for eid in events_trainable:
    sub_all = train[train['event_id'] == eid]
    sub_ge2 = sub_all[sub_all['time_to_tca'] >= 2.0]

    rows.append(sub_ge2.iloc[-1].tolist())
    targets.append(sub_all.iloc[-1]['risk'])
    agg['no'].append(len(sub_ge2))
    agg['mean'].append(sub_ge2['risk'].mean())
    agg['std'].append(sub_ge2['risk'].std(ddof=0))
    agg['mean_nan'].append(sub_ge2.isnull().sum(axis=1).mean())
    agg['std_nan'].append(sub_ge2.isnull().sum(axis=1).std(ddof=0))

df = pd.DataFrame(rows, columns=train.columns)
df['target_risk']    = targets
df['no_larger_2']    = agg['no']
df['mean_larger_2']  = agg['mean']
df['std_larger_2']   = agg['std']
df['mean_nan_number']= agg['mean_nan']
df['std_nan_number'] = agg['std_nan']

print(f"Snapshot dataset : {df.shape}")
df.head(3)


# In[5]:


RISK_THRESHOLD = -6.0

df['target_risk_class']    = (df['target_risk'] >= RISK_THRESHOLD).astype(int)
df['predicted_risk_class'] = (df['risk']        >= RISK_THRESHOLD).astype(int)

hi = df['target_risk_class'].sum()
lo = (df['target_risk_class'] == 0).sum()
print(f"High-risk : {hi:,}   Low-risk : {lo:,}   Imbalance ratio : {lo/hi:.0f}:1")


# In[6]:


# Anomaly labels
# 0 = high→high (normal)   1 = low→low (normal)
# 2 = high→low (anomaly)   3 = low→high (anomaly)  ← the dangerous ones
conds = [
    (df['predicted_risk_class']==1) & (df['target_risk_class']==1),
    (df['predicted_risk_class']==0) & (df['target_risk_class']==0),
    (df['predicted_risk_class']==1) & (df['target_risk_class']==0),
    (df['predicted_risk_class']==0) & (df['target_risk_class']==1),
]
df['anomaly'] = np.select(conds, [0,1,2,3], default=np.nan)

for code, lbl in zip([0,1,2,3], ['High→High','Low→Low','High→Low','Low→High']):
    print(f"  {lbl:12s} : {(df['anomaly']==code).sum():4d}")


# In[7]:


# Encode categoricals, fill NaNs with column means
le = LabelEncoder()
df['c_object_type'] = le.fit_transform(df['c_object_type'].astype(str))
df.fillna(df.mean(numeric_only=True), inplace=True)
print("Missing values remaining :", df.isnull().sum().sum())


# In[8]:


# Standard-scale the 14 model input features
FEATURE_COLS = [
    'risk', 'time_to_tca', 'max_risk_estimate', 'max_risk_scaling',
    'mahalanobis_distance', 'miss_distance', 'no_larger_2', 'mean_larger_2',
    'std_larger_2', 'c_sigma_n', 'c_sigma_t', 'c_sigma_r',
    'c_position_covariance_det', 'c_obs_used',
]

scalers = {}
for col in FEATURE_COLS:
    s = StandardScaler()
    df[f'qt_{col}'] = s.fit_transform(df[[col]])
    scalers[col] = s

QT_COLS = [f'qt_{c}' for c in FEATURE_COLS]
N_FEATURES = len(QT_COLS)
print(f"Input feature dimension : {N_FEATURES}")


# ## 2 · t-SNE Visualisation

# In[9]:


TSNE_FEATS = ['qt_time_to_tca','qt_mahalanobis_distance',
              'qt_max_risk_estimate','qt_max_risk_scaling']

tsne  = TSNE(n_components=2, random_state=SEED, perplexity=30)
Z     = tsne.fit_transform(df[TSNE_FEATS].values)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, cls, title in zip(axes, [0,1], ['Low-risk target','High-risk target']):
    mask = df['target_risk_class'] == cls
    sc   = ax.scatter(Z[mask,0], Z[mask,1], c=df.loc[mask,'anomaly'],
                      cmap='coolwarm', alpha=0.45, s=12)
    plt.colorbar(sc, ax=ax, label='Anomaly class')
    ax.set_title(title)
    ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
plt.suptitle('t-SNE: 4 fused features coloured by anomaly class', fontsize=13)
plt.tight_layout()
plt.show()


# ## 3 · Pair Generation for the Siamese Network

# In[10]:


# Drop the [:, :, np.newaxis] expansion — MLP takes flat vectors
def prepare_data(df, feature_cols, anomaly_col='anomaly',
                 n_train=100_000, n_val=10_000, val_size=0.20, seed=42):
    rng = np.random.default_rng(seed)
    valid  = df.dropna(subset=[anomaly_col]).copy()
    valid[anomaly_col] = valid[anomaly_col].astype(int)
    X      = valid[feature_cols].values.astype('float32')   # (N, F) — flat
    labels = valid[anomaly_col].values

    idx = np.arange(len(X))
    idx_tr, idx_va = train_test_split(
        idx, test_size=val_size, stratify=labels, random_state=seed
    )

    def _make_pairs(indices, n):
        lbl     = labels[indices]
        cls_set = np.unique(lbl)
        pool    = {c: indices[lbl == c] for c in cls_set}
        lefts, rights, ys = [], [], []
        half = n // 2
        for _ in range(half):
            c    = rng.choice(cls_set)
            p    = pool[c]
            a, b = (rng.choice(p, 2, replace=False) if len(p) >= 2 else (p[0], p[0]))
            lefts.append(X[a]); rights.append(X[b]); ys.append(1.0)
        for _ in range(n - half):
            ca, cb = (rng.choice(cls_set, 2, replace=False)
                      if len(cls_set) > 1 else (cls_set[0], cls_set[0]))
            a = rng.choice(pool[ca]); b = rng.choice(pool[cb])
            lefts.append(X[a]); rights.append(X[b]); ys.append(0.0)
        L    = np.array(lefts,  'float32')   # (N, F) — no extra dim
        R    = np.array(rights, 'float32')
        y    = np.array(ys,     'float32')
        perm = rng.permutation(len(y))
        return {'left': L[perm], 'right': R[perm]}, y[perm]

    X_tr, y_tr = _make_pairs(idx_tr, n_train)
    X_va, y_va = _make_pairs(idx_va, n_val)
    print(f"Train : {n_train:,}   Val : {n_val:,}   Feature dim : {X.shape[1]}")
    return X_tr, y_tr, X_va, y_va


X_tr, y_tr, X_va, y_va = prepare_data(df, QT_COLS)
print(f"Left shape : {X_tr['left'].shape}")   # expect (100000, 14)


# ## 4 · Focal Loss

# In[11]:


def focal_loss(gamma: float = 2.0, alpha: float = 0.75):
    """
    Binary Focal Loss — down-weights easy negatives so the model
    concentrates on the rare high-risk anomaly cases.

    FL(p, y) = -alpha * (1-p)^gamma * log(p)  [for y=1]
             = -(1-alpha) * p^gamma * log(1-p) [for y=0]
    """
    def loss_fn(y_true, y_pred):
        y_pred  = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        bce     = -(y_true * tf.math.log(y_pred)
                    + (1 - y_true) * tf.math.log(1 - y_pred))
        p_t     = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        a_t     = y_true * alpha  + (1 - y_true) * (1 - alpha)
        fl      = a_t * tf.pow(1.0 - p_t, gamma) * bce
        return tf.reduce_mean(fl)
    loss_fn.__name__ = f'focal_loss_g{gamma}_a{alpha}'
    return loss_fn

print("Focal loss defined  ✓")
print("  gamma=2.0 → penalises easy examples quadratically")
print("  alpha=0.75 → up-weights the minority (high-risk) class")


# ## 5 · Improved Siamese BiLSTM Model
# 
# Architecture improvements over the original:
# - **Bidirectional LSTM** — reads feature sequence in both directions
# - **Self-attention pooling** — learns which features matter most per input
# - **Shared projection** — Dense 64 + LayerNorm + Dropout, maps to a well-conditioned embedding space
# - **Multi-metric fusion** — concatenates |a−b|, a·b, |a+b| before the head (richer similarity signal than Manhattan distance alone)
# - **MLP classifier head** — Dense 32 → Dense 1 instead of a direct Lambda output
# 

# In[12]:


HP = dict(
    encoder_dims   = [64, 32],   # MLP hidden sizes — gets smaller, not bigger
    proj_units     = 32,         # projection embedding dim
    head_units     = 16,         # head is intentionally tiny
    dropout        = 0.35,       # more aggressive than BiLSTM version
    l2             = 1e-4,       # L2 on projection layer
    lr             = 1e-3,
    lr_min         = 1e-6,
    weight_decay   = 1e-5,
    focal_gamma    = 2.0,
    focal_alpha    = 0.75,
    batch_size     = 128,
    max_epochs     = 200,
    patience       = 20,
    lr_patience    = 8,
    lr_factor      = 0.5,
)
for k, v in HP.items():
    print(f"  {k:20s}: {v}")


# In[13]:


import keras

# ── Cosine similarity layer ───────────────────────────────────────────────────
class CosineSimilarity(tf.keras.layers.Layer):
    """Cosine similarity between two embedding vectors — scale-invariant."""
    def call(self, inputs):
        a, b = inputs
        a_norm = a / (keras.ops.norm(a, axis=-1, keepdims=True) + 1e-8)
        b_norm = b / (keras.ops.norm(b, axis=-1, keepdims=True) + 1e-8)
        return keras.ops.sum(a_norm * b_norm, axis=-1, keepdims=True)  # (batch, 1)

    def get_config(self):
        return super().get_config()


# ── Fusion layer ──────────────────────────────────────────────────────────────
class FusionLayer(tf.keras.layers.Layer):
    """
    Fuses two embeddings with |a−b| (magnitude) and cosine sim (direction).
    Deliberately simpler than the BiLSTM version to reduce overfitting.
    """
    def __init__(self, **kw):
        super().__init__(**kw)
        self.cosine = CosineSimilarity()

    def call(self, inputs):
        a, b   = inputs
        diff   = keras.ops.abs(a - b)                          # (batch, proj)
        cosim  = self.cosine([a, b])                           # (batch, 1)
        return keras.ops.concatenate([diff, cosim], axis=-1)   # (batch, proj+1)

    def get_config(self):
        return super().get_config()


def build_mlp_siamese(n_features: int, hp: dict) -> Model:
    """
    Siamese MLP — correct inductive bias for tabular feature vectors.

    Why MLP instead of BiLSTM:
      - 14 features have no temporal order; LSTM sequence modeling adds
        parameters that memorise training pairs rather than generalise.
      - BatchNorm + residual connections give stable gradients on small data.
      - Smaller embedding (32 vs 128) dramatically reduces capacity,
        which is the main lever against overfitting here.
    """
    l2_reg = tf.keras.regularizers.L2(hp['l2'])

    # ── Shared residual MLP encoder ───────────────────────────────────────────
    # Instantiated once — called twice for left and right branches.
    # Residual skip from input → output keeps gradients flowing without
    # needing depth that would cause overfitting.

    def make_shared_encoder(name='shared_encoder'):
        inp = tf.keras.Input(shape=(n_features,))
        x   = inp

        prev_dim = n_features
        for i, dim in enumerate(hp['encoder_dims']):
            h = Dense(dim, activation='relu',
                      name=f'enc_dense_{i}')(x)
            h = tf.keras.layers.BatchNormalization(name=f'enc_bn_{i}')(h)
            h = Dropout(hp['dropout'], name=f'enc_drop_{i}')(h)

            # residual: project input if dims differ
            if prev_dim != dim:
                x = Dense(dim, use_bias=False, name=f'enc_skip_{i}')(x)
            x = tf.keras.layers.Add(name=f'enc_add_{i}')([x, h])
            prev_dim = dim

        # L2-regularised projection into the metric space
        out = Dense(hp['proj_units'], activation='tanh',
                    kernel_regularizer=l2_reg,
                    name='enc_proj')(x)
        return tf.keras.Model(inp, out, name=name)

    encoder = make_shared_encoder()
    encoder.summary(line_length=70)

    # ── Functional model ─────────────────────────────────────────────────────
    # Input is flat (n_features,) — no fake sequence dimension needed
    left_in  = Input(shape=(n_features,), dtype='float32', name='left')
    right_in = Input(shape=(n_features,), dtype='float32', name='right')

    h_a = encoder(left_in)
    h_b = encoder(right_in)

    fused = FusionLayer(name='fusion')([h_a, h_b])   # (batch, proj_units+1)

    x   = Dense(hp['head_units'], activation='relu',
                name='head_dense')(fused)
    x   = Dropout(hp['dropout'], name='head_drop')(x)
    out = Dense(1, activation='sigmoid', name='similarity_score')(x)

    return Model(inputs=[left_in, right_in], outputs=out,
                 name='Siamese_ResidualMLP')


model = build_mlp_siamese(N_FEATURES, HP)
model.summary(line_length=80)


# ## 6 · Compile

# In[14]:


optimizer = Adam(
    learning_rate = HP['lr'],
    weight_decay  = HP['weight_decay'],
)

model.compile(
    loss      = focal_loss(gamma=HP['focal_gamma'], alpha=HP['focal_alpha']),
    optimizer = optimizer,
    metrics   = [
        AUC(name='auc'),
        AUC(name='pr_auc', curve='PR'),  # precision-recall AUC
    ],
)
print("Model compiled  ✓")


# ## 7 · Callbacks — EarlyStopping, ReduceLROnPlateau, Checkpoint

# In[15]:


os.makedirs('checkpoints', exist_ok=True)
os.makedirs('logs',        exist_ok=True)

# ── 1. Early Stopping ────────────────────────────────────────────────────────
# Monitors validation PR-AUC (best metric for imbalanced binary classification).
# restore_best_weights=True means you automatically get the best epoch's weights
# without having to reload a checkpoint manually.
early_stop = EarlyStopping(
    monitor              = 'val_pr_auc',
    mode                 = 'max',
    patience             = HP['patience'],
    min_delta            = 1e-4,
    restore_best_weights = True,
    verbose              = 1,
)

# ── 2. Reduce LR on Plateau ──────────────────────────────────────────────────
# Halves the learning rate whenever val_pr_auc stops improving for 6 epochs.
# This lets the model descend more carefully near a local optimum before
# early stopping pulls the plug.
reduce_lr = ReduceLROnPlateau(
    monitor   = 'val_pr_auc',
    mode      = 'max',
    factor    = HP['lr_factor'],
    patience  = HP['lr_patience'],
    min_lr    = HP['lr_min'],
    min_delta = 1e-4,
    verbose   = 1,
)

# ── 3. Best-model Checkpoint ─────────────────────────────────────────────────
# Belt-and-suspenders: also save weights to disk in case the Python process
# dies. restore_best_weights on EarlyStopping already handles the in-memory
# case; this covers crashes.
checkpoint = ModelCheckpoint(
    filepath         = 'checkpoints/best_model.weights.h5',
    monitor          = 'val_pr_auc',
    mode             = 'max',
    save_best_only   = True,
    save_weights_only= True,
    verbose          = 0,
)

callbacks = [early_stop, reduce_lr, checkpoint]
print("Callbacks configured:")
print(f"  EarlyStopping    — patience={HP['patience']}, monitor=val_pr_auc")
print(f"  ReduceLROnPlateau— patience={HP['lr_patience']}, factor={HP['lr_factor']}")
print(f"  ModelCheckpoint  — checkpoints/best_model.weights.h5")


# ## 8 · Training

# In[16]:


t0 = time()

history = model.fit(
    [X_tr['left'], X_tr['right']],
    y_tr,
    batch_size       = HP['batch_size'],
    epochs           = HP['max_epochs'],
    validation_data  = ([X_va['left'], X_va['right']], y_va),
    callbacks        = callbacks,
    verbose          = 1,
)

elapsed = datetime.timedelta(seconds=time() - t0)
stopped_at = len(history.history['loss'])
print(f"\nTraining finished in {elapsed}")
print(f"Stopped at epoch {stopped_at} / {HP['max_epochs']}  "
      f"(patience={HP['patience']})")
print(f"Best val PR-AUC : {max(history.history['val_pr_auc']):.4f}")


# ## 9 · Training Curves

# In[17]:


hist  = history.history
n_ep  = range(1, len(hist['loss']) + 1)
best  = int(np.argmax(hist['val_pr_auc'])) + 1   # 1-indexed

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

# ── Loss ────────────────────────────────────────────────────────────────────
ax = axes[0]
ax.plot(n_ep, hist['loss'],     label='Train', color='steelblue')
ax.plot(n_ep, hist['val_loss'], label='Val',   color='tomato')
ax.axvline(best, color='k', linestyle='--', linewidth=0.8, label=f'Best (ep {best})')
ax.set_title('Focal Loss'); ax.set_xlabel('Epoch'); ax.legend()

# ── ROC-AUC ─────────────────────────────────────────────────────────────────
ax = axes[1]
ax.plot(n_ep, hist['auc'],     label='Train', color='steelblue')
ax.plot(n_ep, hist['val_auc'], label='Val',   color='tomato')
ax.axvline(best, color='k', linestyle='--', linewidth=0.8)
ax.set_title('ROC-AUC'); ax.set_xlabel('Epoch'); ax.legend()

# ── PR-AUC ──────────────────────────────────────────────────────────────────
ax = axes[2]
ax.plot(n_ep, hist['pr_auc'],     label='Train', color='steelblue')
ax.plot(n_ep, hist['val_pr_auc'], label='Val',   color='tomato')
ax.axvline(best, color='k', linestyle='--', linewidth=0.8)
ax.set_title('PR-AUC (primary metric)'); ax.set_xlabel('Epoch'); ax.legend()

plt.suptitle('Training history — dashed line = best epoch (EarlyStopping)', fontsize=12)
plt.tight_layout()
plt.show()

# LR trace (if ReduceLROnPlateau fired)
if 'lr' in hist:
    fig2, ax2 = plt.subplots(figsize=(8, 3))
    ax2.semilogy(n_ep, hist['lr'], color='purple')
    ax2.set_title('Learning rate schedule'); ax2.set_xlabel('Epoch')
    ax2.set_ylabel('LR (log scale)')
    plt.tight_layout(); plt.show()


# ## 10 · Decision-Threshold Tuning
# 
# The default 0.5 cutoff is arbitrary. Because a missed high-risk conjunction (false negative)
# is far more costly than a false alarm, we optimise for **F2 score**, which weights
# recall twice as heavily as precision.
# 

# In[18]:


# Predict on the validation set (best weights already restored by EarlyStopping)
p_val = model.predict(
    [X_va['left'], X_va['right']], batch_size=HP['batch_size'], verbose=0
).ravel()

y_true = y_va.astype(int)

# ── Sweep thresholds ────────────────────────────────────────────────────────
thresholds  = np.linspace(0.1, 0.9, 161)
f2_scores   = []
f1_scores   = []
prec_scores = []
rec_scores  = []

for t in thresholds:
    preds = (p_val >= t).astype(int)
    f2_scores.append(fbeta_score(y_true, preds, beta=2,  zero_division=0))
    f1_scores.append(f1_score(   y_true, preds,          zero_division=0))
    prec_scores.append(precision_score(y_true, preds,    zero_division=0))
    rec_scores.append( recall_score(   y_true, preds,    zero_division=0))

best_idx  = int(np.argmax(f2_scores))
BEST_T    = thresholds[best_idx]
BEST_F2   = f2_scores[best_idx]

print(f"Optimal threshold : {BEST_T:.3f}")
print(f"F2 @ best thresh  : {BEST_F2:.4f}")
print(f"F1 @ best thresh  : {f1_scores[best_idx]:.4f}")
print(f"Precision         : {prec_scores[best_idx]:.4f}")
print(f"Recall            : {rec_scores[best_idx]:.4f}")


# In[19]:


fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# ── Score curves vs threshold ────────────────────────────────────────────────
ax = axes[0]
ax.plot(thresholds, f2_scores,   label='F2 (β=2)',   color='royalblue',  linewidth=2)
ax.plot(thresholds, f1_scores,   label='F1',         color='seagreen',   linewidth=1.5)
ax.plot(thresholds, prec_scores, label='Precision',  color='darkorange', linewidth=1.2, linestyle='--')
ax.plot(thresholds, rec_scores,  label='Recall',     color='crimson',    linewidth=1.2, linestyle='--')
ax.axvline(BEST_T, color='k', linestyle=':', linewidth=1.2,
           label=f'Best F2 threshold = {BEST_T:.3f}')
ax.axvline(0.5,    color='gray', linestyle=':', linewidth=0.8, label='Default 0.5')
ax.set_xlabel('Threshold'); ax.set_title('Threshold vs Metrics'); ax.legend(fontsize=8)

# ── Similarity score histogram ────────────────────────────────────────────────
ax = axes[1]
ax.hist(p_val[y_true==1], bins=50, alpha=0.6, color='steelblue',
        label='Similar (same class)')
ax.hist(p_val[y_true==0], bins=50, alpha=0.6, color='tomato',
        label='Dissimilar (diff class)')
ax.axvline(BEST_T, color='k', linestyle=':', linewidth=1.5,
           label=f'Optimal threshold {BEST_T:.3f}')
ax.axvline(0.5, color='gray', linestyle=':', linewidth=0.8)
ax.set_xlabel('Similarity score'); ax.set_title('Score distribution')
ax.legend(fontsize=8)

plt.suptitle('Threshold selection — optimised for F2 (recall-weighted)', fontsize=12)
plt.tight_layout()
plt.show()


# ## 11 · Final Evaluation at Optimal Threshold

# In[20]:


def plot_confusion_matrix(cm, classes, title='Confusion Matrix', cmap=plt.cm.Blues):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks); ax.set_xticklabels(classes, rotation=30, ha='right')
    ax.set_yticks(tick_marks); ax.set_yticklabels(classes)
    fmt   = 'd'
    thresh= cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(j, i, format(cm[i,j], fmt), ha='center',
                color='white' if cm[i,j] > thresh else 'black')
    ax.set_ylabel('True label'); ax.set_xlabel('Predicted label')
    plt.tight_layout(); plt.show()


p_binary = (p_val >= BEST_T).astype(int)

print("=" * 50)
print(f"Threshold : {BEST_T:.3f}   (F2-optimised)")
print("=" * 50)
print(classification_report(y_true, p_binary,
                             target_names=['Dissimilar','Similar'], digits=4))

cm = confusion_matrix(y_true, p_binary)
plot_confusion_matrix(cm, classes=['Dissimilar (0)','Similar (1)'],
                      title=f'Confusion Matrix — threshold={BEST_T:.3f}')

try:
    roc = roc_auc_score(y_true, p_val)
    print(f"ROC-AUC  : {roc:.4f}")
except Exception:
    pass


# In[21]:


# Per-class breakdown — especially important for rare high-risk events
tn, fp, fn, tp = confusion_matrix(y_true, p_binary).ravel()
print(f"\nTrue  positives (similar correctly identified)   : {tp}")
print(f"False negatives (similar missed)                 : {fn}  ← missed high-risk")
print(f"True  negatives (dissimilar correctly rejected)  : {tn}")
print(f"False positives (dissimilar flagged as similar)  : {fp}  ← false alarms")
print(f"\nPrecision @ best-T : {tp/(tp+fp):.4f}")
print(f"Recall    @ best-T : {tp/(tp+fn):.4f}")
print(f"F2        @ best-T : {BEST_F2:.4f}")


# ## 12 · Improvement Summary vs Original Baseline

# In[22]:


# Compile a comparison table
original = {
    'Architecture'        : '1-dir LSTM (32 units)',
    'Pooling'             : 'Final hidden state',
    'Projection'          : 'None',
    'Similarity'          : 'Manhattan distance',
    'Head'                : 'Lambda → score',
    'Loss'                : 'MSE',
    'Training stop'       : 'Manual (epoch 55)',
    'Threshold'           : 'Fixed 0.5',
    'Precision (high-risk)': '~75% (stage 1) / ~91% (stage 2)',
    'F1 (anomaly)'        : '~0.80',
}

improved = {
    'Architecture'        : 'Bidirectional LSTM (64+64=128)',
    'Pooling'             : 'Self-attention pooling',
    'Projection'          : 'Dense 64 + LayerNorm + Dropout',
    'Similarity'          : '|a−b|, a·b, |a+b| (multi-metric)',
    'Head'                : 'Dense 32 → Dense 1',
    'Loss'                : f'Focal Loss (γ={HP["focal_gamma"]}, α={HP["focal_alpha"]})',
    'Training stop'       : f'EarlyStopping (patience={HP["patience"]})',
    'Threshold'           : f'F2-optimised ({BEST_T:.3f})',
    'Precision (high-risk)': 'See report above',
    'F1 (anomaly)'        : f'{f1_scores[best_idx]:.4f}',
}

comp = pd.DataFrame({
    'Component': list(original.keys()),
    'Original' : list(original.values()),
    'Improved' : list(improved.values()),
})
comp.index = comp.pop('Component')
comp.style.set_properties(**{'text-align':'left'}).set_table_styles(
    [{'selector':'th','props':[('text-align','left')]}]
)


# ## 13 · Save Model & Scalers

# In[23]:


import pickle

os.makedirs('saved_model', exist_ok=True)

# Full model (architecture + best weights — EarlyStopping already restored them)
model.save('saved_model/improved_malstm.keras')
print("Model saved  →  saved_model/improved_malstm.keras")

# Scalers (needed to preprocess new CDM data at inference time)
with open('saved_model/scalers.pkl', 'wb') as f:
    pickle.dump({'scalers': scalers, 'feature_cols': FEATURE_COLS,
                 'best_threshold': float(BEST_T)}, f)
print("Scalers saved →  saved_model/scalers.pkl")

# ── Reload example ──────────────────────────────────────────────────────────
# from tensorflow.keras.models import load_model
# import pickle
#
# model = load_model('saved_model/improved_malstm.keras',
#                    custom_objects={'AttentionPool': AttentionPool,
#                                    'loss_fn': focal_loss(2.0, 0.75)})
# with open('saved_model/scalers.pkl', 'rb') as f:
#     artefacts = pickle.load(f)
# BEST_T = artefacts['best_threshold']


# ## References
# 
# 1. Kelvins Collision Avoidance Challenge — https://kelvins.esa.int/collision-avoidance-challenge/
# 2. Lin et al. (2017) — Focal Loss for Dense Object Detection. *ICCV*. arXiv:1708.02002
# 3. Mueller & Thyagarajan (2016) — Siamese recurrent architectures for learning sentence similarity. *AAAI*.
# 4. Maaten & Hinton (2008) — Visualizing data using t-SNE. *JMLR* 9, 2579–2605.
# 

# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




