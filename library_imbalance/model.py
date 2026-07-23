import os
import random
import re
import time
import numpy as np

from typing import List, Dict

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    SimpleRNN, LSTM, GRU, Bidirectional,
    Conv1D, Conv2D,
    GlobalAveragePooling1D, GlobalAveragePooling2D, GlobalMaxPooling1D, Flatten,
    Reshape,
    Concatenate, Add, Multiply,
    Layer,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.utils import register_keras_serializable


def set_random_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def quantile_loss(q: float):
    def loss(y_true, y_pred):
        e = y_true - y_pred
        return tf.reduce_mean(tf.maximum(q*e, (q-1)*e))
    return loss

@register_keras_serializable(package="library_imbalance", name="FeatureSlice")
class FeatureSlice(Layer):
    def __init__(self, start: int, size: int, **kwargs):
        super().__init__(**kwargs)
        self.start = int(start)
        self.size = int(size)

    def call(self, inputs):
        return inputs[:, self.start:self.start + self.size]

    def get_config(self):
        config = super().get_config()
        config.update({"start": self.start, "size": self.size})
        return config


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]+", "_", name).strip("_") or "feature"


def _group_feature_sequences(names: List[str], marker: str):
    groups = []
    i = 0
    while i < len(names):
        name = names[i]
        base = name.rsplit(marker, 1)[0]
        size = 0
        while i + size < len(names):
            candidate = names[i + size]
            if marker not in candidate:
                break
            if candidate.rsplit(marker, 1)[0] != base:
                break
            size += 1
        groups.append({"name": base, "size": size})
        i += size
    total = sum(g["size"] for g in groups)
    return groups, total


def infer_feature_structure(feature_names: List[str]) -> Dict[str, Dict[str, int]]:
    feature_names = feature_names or []
    lag_names  = [f for f in feature_names if "_lag" in f]
    lead_names = [f for f in feature_names if "_lead" in f]

    lag_groups, lag_total = _group_feature_sequences(lag_names, "_lag") if lag_names else ([], 0)
    lead_groups, lead_total = _group_feature_sequences(lead_names, "_lead") if lead_names else ([], 0)
    extra_size = max(len(feature_names) - lag_total - lead_total, 0)

    return {
        "lag": {
            "size": lag_total,
            "groups": lag_groups,
        },
        "lead": {
            "size": lead_total,
            "groups": lead_groups,
        },
        "extra": {"size": extra_size},
    }







import keras
from keras import ops as K
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models


def smooth_abs(x, eps = 1e-9): # absolute value RELU
    return keras.ops.sqrt(keras.ops.square(x) + eps) 

def smooth_sign(x): # sign
    return keras.ops.tanh(x)

def smooth_max(x, y): # maximum
    return y + keras.ops.softplus(x - y)

def smooth_min(x, y):
    return -smooth_max(-x, -y)


def gate_first(x):
    return x[:, :1]

def gate_second(x):
    return x[:, 1:2]

def get_gate_weights_softmax(gate_in, name):
    """
    Simple function to obtain the weights for one gate with only one gate input. e.g.: SystemImbalance to check whether it is < 0 or > 0
    More than one input does not work here. e.g.: to check SystemImbalance < 0 AND E_pos < 0
    
    Input: input for gate, i.e. representation
    Output: two gate weights
    """
    # "split" into two
    gate = layers.Dense(2, activation = "softmax", name = name)(gate_in)

    # obtain two weights
    gate_w0 = layers.Lambda(gate_first, name = f"{name}_w0", output_shape = (1,))(gate)
    gate_w1 = layers.Lambda(gate_second, name = f"{name}_w1", output_shape = (1,))(gate)

    return gate_w0, gate_w1

def get_weighted_frac_safe(numer_rep, denom_rep, label, hidden_units):

    """
    General function to compute safe fraction using a gate.

    Input:
    - numer_rep is the numerator.
    - denom_rep is the denominator.
    - label is a string for labeling the layers.

    Output: Approximation
    """

    # gate input is denominator
    gate_denom = layers.Dense(2, activation="softmax", name = f"gate_denominator_{label}")(denom_rep)

    # it is sufficient to obtain only one component of the gate, as the component would be multiplied with 0 either way.
    gate_denom_pos = layers.Lambda(gate_first, name = f"gate_denom_{label}_pos", output_shape=(1,))(gate_denom)
    frac_rep = layers.Lambda(safe_div_pair, output_shape=(hidden_units,))([numer_rep, denom_rep])

    return layers.Multiply(name = f"P_{label}_rep")([frac_rep, gate_denom_pos])


def safe_div_pair(tensors, eps=1e-7):
    P, L = tensors
    sign = tf.where(L >= 0.0, 1.0, -1.0)
    denom = sign * smooth_max(tf.abs(L), eps)
    frac = P / denom
    return frac


def safe_div_pair(tensors, eps=1e-7):
    P, L = tensors
    frac = P / smooth_max(tf.abs(L), eps)
    return frac


def get_weighted_frac_safe(numer_rep, denom_rep, label, hidden_units):

    """
    General function to compute safe fraction using a gate.

    Input:
    - numer_rep is the numerator.
    - denom_rep is the denominator.
    - label is a string for labeling the layers.

    Output: Approximation
    """

    # gate input is denominator
    #gate_denom = layers.Dense(1, activation="sigmoid", name = f"gate_denominator_{label}")(denom_rep)
    # layers.Multiply(name = f"P_{label}_rep")([frac_rep, gate_denom])
    # it is sufficient to obtain only one component of the gate, as the component would be multiplied with 0 either way.
    frac_rep = layers.Lambda(safe_div_pair, output_shape=(hidden_units,))([numer_rep, denom_rep])

    return frac_rep 



'''
## A. Balancing-Energy Price Component
'''

def get_P_RE(E_aFRR_pos_rep, E_mFRR_pos_rep, E_aFRR_neg_rep, E_mFRR_neg_rep, 
             system_imbalance_rep, 
             P_aFRR_pos_rep, P_mFRR_pos_rep, P_aFRR_neg_rep, P_mFRR_neg_rep, 
             P_VoAA_pos_rep, P_VoAA_neg_rep, hidden_units):

    # sum of activated quantities
    E_sum_pos = E_aFRR_pos_rep + E_mFRR_pos_rep
    E_sum_neg = E_aFRR_neg_rep + E_mFRR_neg_rep

    # quantity-weighted average
    P_act_pos = get_weighted_frac_safe(E_aFRR_pos_rep * P_aFRR_pos_rep + E_mFRR_pos_rep * P_mFRR_pos_rep, E_sum_pos, "RE_pos", hidden_units)
    P_act_neg = get_weighted_frac_safe(E_aFRR_neg_rep * P_aFRR_neg_rep + E_mFRR_neg_rep * P_mFRR_neg_rep, E_sum_neg, "RE_neg", hidden_units)
    
    gate_in = layers.Concatenate(name="gate_RE_in")([layers.Activation("tanh")(E_sum_pos), layers.Activation("tanh")(E_sum_neg), system_imbalance_rep])  # (B, 3H)
    #gate_in = layers.Concatenate(name="gate_RE_in")([E_sum_pos, E_sum_neg, system_imbalance_rep])  
    
    W = layers.Dense(4, activation="softmax", name="gate_RE")(gate_in)  # (B,4)
    w0 = W[:, 0:1]
    w1 = W[:, 1:2]
    w2 = W[:, 2:3]
    w3 = W[:, 3:4]

    # broadcast weights (B,1) -> (B,H)
    onesH = K.ones_like(P_act_pos)
    w0H, w1H, w2H, w3H = w0 * onesH, w1 * onesH, w2 * onesH, w3 * onesH

    # -------------------------
    # Weighted sum of 4 vector terms
    # -------------------------
    P_RE = layers.Add(name="P_RE_rep")([
        layers.Multiply()([P_act_pos,      w0H]),
        layers.Multiply()([P_act_neg,      w1H]),
        layers.Multiply()([P_VoAA_pos_rep, w2H]),
        layers.Multiply()([P_VoAA_neg_rep, w3H]),
    ])  # (B,H)

    return P_RE


'''
## B. Market-Reference Price Component 
'''

def ramp_function(P_rep, V_rep, C4, label):
    C4_t = K.ones_like(V_rep) * K.cast(C4, V_rep.dtype)
    gate_in = layers.Concatenate(name=f"gate_ramp_in_{label}")([V_rep, C4_t])
    W = layers.Dense(3, activation="softmax", name=f"gate_ramp_{label}")(gate_in)

    w0 = W[:,0:1]
    w1 = W[:,1:2]
    w2 = W[:,2:3]
    onesH = K.ones_like(P_rep)

    term0 = -onesH
    term1 = (V_rep/(C4_t + 1e-7)) * onesH
    term2 = onesH

    ramp_rep = (term0 * (w0*onesH) + term1 * (w1*onesH) + term2 * (w2*onesH))
    return ramp_rep


def get_P_EX(
    P_ID15_nemo_rep, L_ID15_rep, P_ID60_nemo_rep, L_ID60_rep, P_DA_nemo_rep,
    system_imbalance_rep,
    C0, C1, C2, C3, C4, C5, C6):

    # index prices
    P_ID15_rep = P_ID15_nemo_rep
    P_ID60_rep = P_ID60_nemo_rep
    P_DA_rep   = P_DA_nemo_rep

    # ramp(V)
    ramp_ID15 = ramp_function(P_ID15_rep, system_imbalance_rep, C4, "ID15")
    ramp_ID60 = ramp_function(P_ID60_rep, system_imbalance_rep, C4, "ID60")
    ramp_DA   = ramp_function(P_DA_rep,   system_imbalance_rep, C4, "DA")

    # broadcast constants
    C0_t = K.cast(C0, P_ID15_rep.dtype)

    C1_t = K.ones_like(P_ID15_rep) * K.cast(C1, P_ID15_rep.dtype)
    C2_t = K.ones_like(P_ID60_rep) * K.cast(C2, P_ID60_rep.dtype)
    C3_t = K.ones_like(P_DA_rep)   * K.cast(C3, P_DA_rep.dtype)

    # markup
    m1 = smooth_max(C1_t, C0_t * smooth_abs(P_ID15_rep))
    m2 = smooth_max(C2_t, C0_t * smooth_abs(P_ID60_rep))
    m3 = smooth_max(C3_t, C0_t * smooth_abs(P_DA_rep))

    # ramped prices
    P_ID15_mkt = P_ID15_rep + ramp_ID15 * m1
    P_ID60_mkt = P_ID60_rep + ramp_ID60 * m2
    P_DA_mkt   = P_DA_rep   + ramp_DA   * m3

    # =========================================================
    # liquidity-based weights from Eqs. (13)-(15)
    # w_ID15 = min(1, L_ID15 / C5)
    # w_ID60 = min(1 - w_ID15, L_ID60 / C6)
    # w_DA   = 1 - w_ID15 - w_ID60
    # =========================================================
    one15 = K.ones_like(L_ID15_rep)
    one60 = K.ones_like(L_ID60_rep)

    C5_t = K.cast(C5, L_ID15_rep.dtype)
    C6_t = K.cast(C6, L_ID60_rep.dtype)

    w_ID15_rep = smooth_min(one15, L_ID15_rep / C5_t)
    w_ID60_rep = smooth_min(one60 - w_ID15_rep, L_ID60_rep / C6_t)
    w_DA_rep   = one15 - w_ID15_rep - w_ID60_rep

    # broadcast weights
    w15H = w_ID15_rep * K.ones_like(P_ID15_mkt)
    w60H = w_ID60_rep * K.ones_like(P_ID60_mkt)
    wDAH = w_DA_rep   * K.ones_like(P_DA_mkt)

    P_EX = (P_ID15_mkt * w15H + P_ID60_mkt * w60H + P_DA_mkt * wDAH)

    # P_base
    P_ID15_rep = P_ID15_nemo_rep
    P_ID60_rep = P_ID60_nemo_rep
    P_DA_rep   = P_DA_nemo_rep

    P_base = layers.Add(name="P_EX_basis")([
        layers.Multiply()([P_ID15_rep, w_ID15_rep]),
        layers.Multiply()([P_ID60_rep, w_ID60_rep]),
        layers.Multiply()([P_DA_rep,   w_DA_rep]),
    ])
    return P_EX, P_base


'''
## C. Scarcity-Function Price Component
'''

def get_P_SC(P_base, system_imbalance_rep, C7, C8, C9, C10):
    """
    term0: P_EX
    term1: P_EX + sgn(V)*P_cut*((|V|-L_tot)/(L_cut-L_tot))^3
    term2: P_EX + sgn(V)*P_cut*((L_sca-L_tot)/(L_cut-L_tot))^3
    gate inputs: [|V|, L_tot, L_sca] -> softmax over 3 branches -> weighted sum
    """

    P_EX_basis_rep = P_base

    # -------------------------
    # prepare for three terms
    # -------------------------
    aV = smooth_abs(system_imbalance_rep)    # (B,1)
    sV = smooth_sign(system_imbalance_rep)   # (B,1)

    # broadcast constants to (B,1) tensors (Keras-native ops, no tf.ones_like)
    C7_t = K.ones_like(aV) * K.cast(C7, aV.dtype)
    C8_t = K.ones_like(aV) * K.cast(C8, aV.dtype)
    C9_t = K.ones_like(aV) * K.cast(C9, aV.dtype)
    C10_t = K.ones_like(aV) * K.cast(C10, aV.dtype)

    denom = (C9_t - C7_t) + 1e-7

    # -------------------------
    # three terms
    # -------------------------
    term0 = P_EX_basis_rep

    ratio1 = (aV - C7_t) / denom
    term1  = P_EX_basis_rep + sV * C10_t * K.power(ratio1, 3.0)

    ratio2 = (C8_t - C7_t) / denom
    term2  = P_EX_basis_rep + sV * C10_t * K.power(ratio2, 3.0)

    # -------------------------
    # softmax gating
    # -------------------------
    gate_in = layers.Concatenate(name="Psc_gate_in")([aV, C7_t, C8_t])
    W = layers.Dense(3, activation="softmax", name="Psc_gate")(gate_in)
    w0 = W[:, 0:1]
    w1 = W[:, 1:2]
    w2 = W[:, 2:3]

    term0_w = layers.Multiply()([term0, w0])
    term1_w = layers.Multiply()([term1, w1])
    term2_w = layers.Multiply()([term2, w2])

    P_SC = layers.Add(name="Psc_mix")([term0_w, term1_w, term2_w])                       # (B,1)
    return P_SC



'''
## Main
'''

import pandas as pd


def multi_quantile_pinball_loss(quantiles):
    qs = tf.constant(quantiles, dtype=tf.float32)  # (Q,)
    qs = tf.reshape(qs, (1, -1))                   # (1,Q) for broadcasting

    def loss(y_true, y_pred):
        # y_true: (B,) or (B,1)
        # y_pred: (B,Q)
        y_true = tf.cast(y_true, tf.float32)
        y_true = tf.reshape(y_true, (-1, 1))       # (B,1)

        e = y_true - y_pred                        # (B,Q)
        # pinball: max(q*e, (q-1)*e)
        L = tf.maximum(qs * e, (qs - 1.0) * e)     # (B,Q)
        return tf.reduce_mean(L)                   # scalar: mean over B and Q
    return loss


def _stack_lags(frame: pd.DataFrame, base: str, lags=(1,2,3)):
    cols = [f"{base}_lag{L}" for L in lags]
    return frame[cols].to_numpy(dtype="float32")

def to_model_inputs(frame: pd.DataFrame, lags=(1,2,3), mode='FullFeature'):
    if mode == 'OnlyPrice':
        return [
        _stack_lags(frame, "imbalance_price", lags),
    ]

    else: 
        return [
            _stack_lags(frame, "system_imbalance", lags),

            _stack_lags(frame, "E_aFRR_pos", lags),
            _stack_lags(frame, "E_mFRR_pos", lags),
            _stack_lags(frame, "P_aFRR_pos", lags),
            _stack_lags(frame, "P_mFRR_pos", lags),

            _stack_lags(frame, "E_aFRR_neg", lags),
            _stack_lags(frame, "E_mFRR_neg", lags),
            _stack_lags(frame, "P_aFRR_neg", lags),
            _stack_lags(frame, "P_mFRR_neg", lags),

            _stack_lags(frame, "P_aFRR_pos_MOL", lags),
            _stack_lags(frame, "P_aFRR_neg_MOL", lags),

            _stack_lags(frame, "P_ID15_nemo", lags),
            _stack_lags(frame, "P_ID60_nemo", lags),
            _stack_lags(frame, "P_DA_nemo", lags),

            _stack_lags(frame, "L_ID15", lags),
            _stack_lags(frame, "L_ID60", lags),
            _stack_lags(frame, "L_DA", lags),
        ]


def HierarchicalQuantileHeadQ50(shared_representation, quantiles, name_prefix="hq"):
    """
    Hierarchical quantile head centered at q=0.50.

    It guarantees monotonic quantiles by constructing lower and upper quantiles
    through cumulative non-negative residuals from the median.

    Args:
        shared_representation: Tensor, final latent representation.
        quantiles: list of float, e.g. [0.1, 0.25, 0.5, 0.75, 0.9].
        name_prefix: str, prefix for layer names.

    Returns:
        Tensor of shape (batch_size, len(quantiles)), ordered according to the
        original quantile order.
    """

    sorted_quantiles = sorted(quantiles)

    if 0.5 not in sorted_quantiles:
        raise ValueError("HierarchicalQuantileHeadQ50 requires quantile 0.5.")

    median_index = sorted_quantiles.index(0.5)

    def q_name(q):
        return f"{int(round(q * 100)):02d}"

    # Median prediction
    output_median = layers.Dense(
        1, 
        activation="linear", 
        name=f"{name_prefix}_q{q_name(0.5)}"
    )(shared_representation)

    outputs = {0.5: output_median}

    # Upper quantiles: q > 0.5
    prev_output = output_median
    for q in sorted_quantiles[median_index + 1:]:
        residual = layers.Dense(
            1,
            activation="linear",
            name=f"{name_prefix}_residual_q{q_name(q)}"
        )(shared_representation)

        residual = layers.Activation(
            "softplus",
            name=f"{name_prefix}_positive_residual_q{q_name(q)}"
        )(residual)

        output_q = layers.Add(
            name=f"{name_prefix}_q{q_name(q)}"
        )([prev_output, residual])

        outputs[q] = output_q
        prev_output = output_q

    # Lower quantiles: q < 0.5
    prev_output = output_median
    for q in reversed(sorted_quantiles[:median_index]):
        residual = layers.Dense(
            1,
            activation="linear",
            name=f"{name_prefix}_residual_q{q_name(q)}"
        )(shared_representation)

        residual = layers.Activation(
            "softplus",
            name=f"{name_prefix}_positive_residual_q{q_name(q)}"
        )(residual)

        output_q = layers.Subtract(
            name=f"{name_prefix}_q{q_name(q)}"
        )([prev_output, residual])

        outputs[q] = output_q
        prev_output = output_q

    # Return tensor ordered according to the original quantile list
    ordered_outputs = [outputs[q] for q in quantiles]

    output = layers.Concatenate(
        axis=-1,
        name=f"{name_prefix}_output"
    )(ordered_outputs)

    return output


def build_MRINN(CASE_FOR_OUTPUT, X_train, y_train, X_val, y_val, 
               hidden_units, num_layer,  epochs, 
               C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, C10, activation='swish', lags=(1,2,3), quantiles=[0.1, 0.5, 0.9]):
    L = len(lags)
    Q = len(quantiles)

    system_imbalance_in = layers.Input(shape=(L,), name="system_imbalance")

    P_ID15_nemo_in = layers.Input(shape=(L,), name="P_ID15_nemo_in")
    P_ID60_nemo_in = layers.Input(shape=(L,), name="P_ID60_nemo_in")
    P_DA_nemo_in   = layers.Input(shape=(L,), name="P_DA_nemo_in")

    L_ID15_in = layers.Input(shape=(L,), name="L_ID15_in")
    L_ID60_in = layers.Input(shape=(L,), name="L_ID60_in")
    L_DA_in   = layers.Input(shape=(L,), name="L_DA_in")

    E_aFRR_pos_in = layers.Input(shape=(L,), name="E_aFRR_pos_in")
    E_mFRR_pos_in = layers.Input(shape=(L,), name="E_mFRR_pos_in")
    P_aFRR_pos_in = layers.Input(shape=(L,), name="P_aFRR_pos_in")
    P_mFRR_pos_in = layers.Input(shape=(L,), name="P_mFRR_pos_in")

    E_aFRR_neg_in = layers.Input(shape=(L,), name="E_aFRR_neg_in")
    E_mFRR_neg_in = layers.Input(shape=(L,), name="E_mFRR_neg_in")
    P_aFRR_neg_in = layers.Input(shape=(L,), name="P_aFRR_neg_in")
    P_mFRR_neg_in = layers.Input(shape=(L,), name="P_mFRR_neg_in")

    P_VoAA_pos_in = layers.Input(shape=(L,), name="P_VoAA_pos_in")
    P_VoAA_neg_in = layers.Input(shape=(L,), name="P_VoAA_neg_in")

    feats_in = [system_imbalance_in, 
                E_aFRR_pos_in, E_mFRR_pos_in, P_aFRR_pos_in, P_mFRR_pos_in,
                E_aFRR_neg_in, E_mFRR_neg_in, P_aFRR_neg_in, P_mFRR_neg_in,
                P_VoAA_pos_in, P_VoAA_neg_in, P_ID15_nemo_in, P_ID60_nemo_in, P_DA_nemo_in,
                L_ID15_in, L_ID60_in, L_DA_in]

    raw_feats_concat = layers.Concatenate(name="raw_feats_concat")(feats_in)

    #-----------------------------------------------------------------
    system_imbalance_rep = system_imbalance_in

    P_ID15_nemo_rep = P_ID15_nemo_in
    P_ID60_nemo_rep = P_ID60_nemo_in
    P_DA_nemo_rep = P_DA_nemo_in

    L_ID15_rep = L_ID15_in
    L_ID60_rep = L_ID60_in
    L_DA_rep = L_DA_in

    E_aFRR_pos_rep = E_aFRR_pos_in
    E_mFRR_pos_rep = E_mFRR_pos_in
    P_aFRR_pos_rep = P_aFRR_pos_in
    P_mFRR_pos_rep = P_mFRR_pos_in

    E_aFRR_neg_rep = E_aFRR_neg_in
    E_mFRR_neg_rep = E_mFRR_neg_in
    P_aFRR_neg_rep = P_aFRR_neg_in
    P_mFRR_neg_rep = P_mFRR_neg_in

    P_VoAA_pos_rep = P_VoAA_pos_in
    P_VoAA_neg_rep = P_VoAA_neg_in


    # REPRESENTATION LAYER
    for i in range(num_layer):
        system_imbalance_rep = layers.Dense(hidden_units, activation, name = f"system_imbalance_rep_{i}")(system_imbalance_rep)

        P_ID15_nemo_rep = layers.Dense(hidden_units, activation = activation, name = f"P_ID15_nemo_rep_{i}")(P_ID15_nemo_rep)
        P_ID60_nemo_rep = layers.Dense(hidden_units, activation = activation, name = f"P_ID60_nemo_rep_{i}")(P_ID60_nemo_rep)
        P_DA_nemo_rep = layers.Dense(hidden_units, activation = activation, name = f"P_DA_nemo_rep_{i}")(P_DA_nemo_rep)

        L_ID15_rep = layers.Dense(hidden_units, activation = activation, name = f"L_ID15_rep_{i}")(L_ID15_rep)
        L_ID60_rep = layers.Dense(hidden_units, activation = activation, name = f"L_ID60_rep_{i}")(L_ID60_rep)
        L_DA_rep = layers.Dense(hidden_units, activation = activation, name = f"L_DA_rep_{i}")(L_DA_rep)

        # Positive
        E_aFRR_pos_rep = layers.Dense(hidden_units, activation = activation, name = f"E_aFRR_pos_rep_{i}")(E_aFRR_pos_rep)
        E_mFRR_pos_rep = layers.Dense(hidden_units, activation = activation, name = f"E_mFRR_pos_rep_{i}")(E_mFRR_pos_rep)
        P_aFRR_pos_rep = layers.Dense(hidden_units, activation = activation, name = f"P_aFRR_pos_rep_{i}")(P_aFRR_pos_rep)
        P_mFRR_pos_rep = layers.Dense(hidden_units, activation = activation, name = f"P_mFRR_pos_rep_{i}")(P_mFRR_pos_rep)

        # negative
        E_aFRR_neg_rep = layers.Dense(hidden_units, activation = activation, name = f"E_aFRR_neg_rep_{i}")(E_aFRR_neg_rep)
        E_mFRR_neg_rep = layers.Dense(hidden_units, activation = activation, name = f"E_mFRR_neg_rep_{i}")(E_mFRR_neg_rep)
        P_aFRR_neg_rep = layers.Dense(hidden_units, activation = activation, name = f"P_aFRR_neg_rep_{i}")(P_aFRR_neg_rep)
        P_mFRR_neg_rep = layers.Dense(hidden_units, activation = activation, name = f"P_mFRR_neg_rep_{i}")(P_mFRR_neg_rep)

        # VoAA
        P_VoAA_pos_rep = layers.Dense(hidden_units, activation = activation, name = f"P_VoAA_pos_rep_{i}")(P_VoAA_pos_rep)
        P_VoAA_neg_rep = layers.Dense(hidden_units, activation = activation, name = f"P_VoAA_neg_rep_{i}")(P_VoAA_neg_rep)

    if CASE_FOR_OUTPUT == "ReservePriceIndex":
        # Reserve price index
        P_RE = get_P_RE(E_aFRR_pos_rep, E_mFRR_pos_rep, E_aFRR_neg_rep, E_mFRR_neg_rep, 
             system_imbalance_rep, 
             P_aFRR_pos_rep, P_mFRR_pos_rep, P_aFRR_neg_rep, P_mFRR_neg_rep, 
             P_VoAA_pos_rep, P_VoAA_neg_rep, hidden_units)
        #output = layers.Dense(Q, activation = "linear", name = "output")(P_RE)
        output = HierarchicalQuantileHeadQ50(
            P_RE,
            quantiles,
            name_prefix="imbalance_price_hq"
        )

        
    elif CASE_FOR_OUTPUT == "ExchangePriceIndex":
        # Exchange price index
        P_EX, P_base = get_P_EX(
            P_ID15_nemo_rep, L_ID15_rep, P_ID60_nemo_rep, L_ID60_rep, P_DA_nemo_rep,
            system_imbalance_rep,
            C0, C1, C2, C3, C4, C5, C6)
        #output = layers.Dense(Q, activation="linear", name = "output")(P_EX)
        output = HierarchicalQuantileHeadQ50(
            P_EX,
            quantiles,
            name_prefix="imbalance_price_hq"
        )

    elif CASE_FOR_OUTPUT == "ScarcityFunction":
        # Exchange price index
        P_EX, P_base = get_P_EX(
            P_ID15_nemo_rep, L_ID15_rep, P_ID60_nemo_rep, L_ID60_rep, P_DA_nemo_rep,
            system_imbalance_rep,
            C0, C1, C2, C3, C4, C5, C6)
        
        # Scarcity Function
        P_SC = get_P_SC(P_base, system_imbalance_rep, C7, C8, C9, C10)
        #output = layers.Dense(Q, activation="linear", name = "output")(P_SC)
        output = HierarchicalQuantileHeadQ50(
            P_SC,
            quantiles,
            name_prefix="imbalance_price_hq"
        )

    elif CASE_FOR_OUTPUT == "ImbalancePrice":
        # Reserve price index
        P_RE = get_P_RE(E_aFRR_pos_rep, E_mFRR_pos_rep, E_aFRR_neg_rep, E_mFRR_neg_rep, 
             system_imbalance_rep, 
             P_aFRR_pos_rep, P_mFRR_pos_rep, P_aFRR_neg_rep, P_mFRR_neg_rep, 
             P_VoAA_pos_rep, P_VoAA_neg_rep, hidden_units)
        
        # Exchange price index
        P_EX, P_base = get_P_EX(
            P_ID15_nemo_rep, L_ID15_rep, P_ID60_nemo_rep, L_ID60_rep, P_DA_nemo_rep,
            system_imbalance_rep,
            C0, C1, C2, C3, C4, C5, C6)
        
        # Scarcity function
        P_SC = get_P_SC(P_base, system_imbalance_rep, C7, C8, C9, C10)

        # Final if condition

        term_final_min = smooth_min(smooth_min(P_RE, P_EX), P_SC)
        term_final_max = smooth_max(smooth_max(P_RE, P_EX), P_SC)
        
        W_final = layers.Dense(2, activation="softmax", name="final_gate")(system_imbalance_rep)
        w0_final = W_final[:, 0:1]
        w1_final = W_final[:, 1:2]

        term0_w = layers.Multiply()([term_final_min, w0_final])
        term1_w = layers.Multiply()([term_final_max, w1_final])
        imbalance_price_rep = layers.Add(name="imbalance_price_rep")([term0_w, term1_w])  
        #output = layers.Dense(Q, activation='linear')(imbalance_price_rep)

        output = HierarchicalQuantileHeadQ50(
            imbalance_price_rep,
            quantiles,
            name_prefix="imbalance_price_hq"
        )
        

    else:
        assert(f"No case for output! {CASE_FOR_OUTPUT}")

    #output = layers.Add(name="final_output_residual")([output_1, output_2])

    print(CASE_FOR_OUTPUT)
    model = models.Model(inputs=feats_in, outputs=output, name="gated_mlp_experiment_with_partial_result")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss=multi_quantile_pinball_loss(quantiles))
    print("Total parameters:", model.count_params())


    ckpt = tf.keras.callbacks.ModelCheckpoint(
            filepath="best_model.keras",
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            save_weights_only=False,  # saves full model (architecture + weights)
            verbose=1,
        )
    
    history = model.fit(
            to_model_inputs(X_train, lags=lags),
            y_train.to_numpy(dtype="float32"),
            validation_data=(to_model_inputs(X_val, lags=lags), y_val.to_numpy(dtype="float32")),
            epochs=epochs,
            batch_size=1024,
            callbacks=[ckpt],
            verbose=0
        )

    return model, history


def make_inference(X_test, lags, quantiles, mode='FullFeature'):
    best_model = tf.keras.models.load_model('best_model.keras',
                                            custom_objects={"safe_div_pair": safe_div_pair, "gate_second": gate_second, "gate_first": gate_first},
                                            compile=False
    )
    train_start = time.perf_counter()
    y_pred_scaled = best_model.predict(to_model_inputs(X_test, lags=lags, mode=mode), verbose=0, batch_size=1024,)  # (N,Q)
    print("Inference time:", time.perf_counter() - train_start)

    yqs = [y_pred_scaled[:, j] for j in range(len(quantiles))]
    
    
    return yqs