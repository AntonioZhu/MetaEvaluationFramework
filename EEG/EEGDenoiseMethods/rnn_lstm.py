import sys
from pathlib import Path
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MetaEvaluationFramework.EEG.EEGdenoiseNet.code.benchmark_networks.Network_structure import RNN_lstm


def RNN_lstm_19ch_shared(datanum, base_model_1ch, n_channels=19):
    """
    Shared-weight 19-channel wrapper around 1-channel RNN_lstm.
    Input : (batch, datanum, 19)
    Output: (batch, datanum, 19)
    """
    inp = tf.keras.Input(shape=(datanum, n_channels))
    ch_outs = []

    for ch in range(n_channels):
        x_ch = tf.keras.layers.Lambda(
            lambda t, c=ch: t[:, :, c:c+1], name=f"slice_ch_{ch}"
        )(inp)  # (B,T,1)
        y_ch = base_model_1ch(x_ch)  # (B,T)
        y_ch = tf.keras.layers.Reshape((datanum, 1), name=f"reshape_ch_{ch}")(y_ch)
        ch_outs.append(y_ch)

    out = tf.keras.layers.Concatenate(axis=-1, name="concat_19ch")(ch_outs)  # (B,T,19)
    return tf.keras.Model(inputs=inp, outputs=out, name="RNN_lstm_19ch_shared")
NOISY_PATH = PROJECT_ROOT / "MetaEvaluationFramework" / "Data" / "TUAR" / "SVD" / "noisy_test.npy"
MODEL_DIR = PROJECT_ROOT / "EEGdenoiseNet" / "results" / "RNN_lstm_without_FD_loss"
OUT_PATH = PROJECT_ROOT / "MetaEvaluationFramework" / "Data" / "TUAR"/ "RNN_lstm_without_FD_loss_denoised.npy"

DATANUM = 500
N_CHANNELS = 19
N_TARGET = 2000

def _pad_or_crop_time(x, target_len):
    """
    x: (N, T, C)
    return: (N, target_len, C)
    """
    t = x.shape[1]
    if t == target_len:
        return x
    if t > target_len:
        start = (t - target_len) // 2
        return x[:, start:start + target_len, :]
    # pad
    pad_total = target_len - t
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    return np.pad(x, ((0, 0), (pad_left, pad_right), (0, 0)), mode="constant")


def find_weight_file(model_dir: Path) -> Path:
    patterns = ["*.weights.h5", "*.h5", "*.keras"]
    for p in patterns:
        hits = sorted(model_dir.glob(p))
        if hits:
            return hits[-1]
    raise FileNotFoundError(f"No weights/model file found in {model_dir}")

def find_base_model_source(model_dir: Path) -> Path:
    """
    Prefer TF SavedModel dirs:
      - RNN_lstm_without_FD_loss/1/denoise_model
      - RNN_lstm_without_FD_loss/2/denoise_model
    Fallback to .h5/.keras files.
    """
    for run_id in ["1", "2"]:
        sm_dir = model_dir / run_id / "denoise_model"
        if (sm_dir / "saved_model.pb").exists():
            return sm_dir

    # fallback
    for p in ["*.weights.h5", "*.h5", "*.keras"]:
        hits = sorted(model_dir.glob(p))
        if hits:
            return hits[-1]

    raise FileNotFoundError(
        f"No SavedModel or weight file found under {model_dir}"
    )

def main():
    noisy = np.load(NOISY_PATH).astype(np.float32)  # (N,19,500)
    if noisy.ndim != 3 or noisy.shape[1] != N_CHANNELS or noisy.shape[2] != DATANUM:
        raise ValueError(f"Expected shape (N,{N_CHANNELS},{DATANUM}), got {noisy.shape}")

    if noisy.shape[0] < N_TARGET:
        raise ValueError(f"Need at least {N_TARGET} epochs, got {noisy.shape[0]}")

    noisy = noisy[:N_TARGET]                         # exact same 2000 epochs
    x = np.transpose(noisy, (0, 2, 1))               # (N,500,19)

    source = find_base_model_source(MODEL_DIR)

    if source.is_dir() and (source / "saved_model.pb").exists():
        base = tf.keras.models.load_model(str(source), compile=False)
    else:
        base = RNN_lstm(DATANUM)
        try:
            base.load_weights(str(source))
        except Exception:
            base = tf.keras.models.load_model(str(source), compile=False)

    # infer expected time length from trained model
    model_len = int(base.input_shape[1]) if base.input_shape[1] is not None else DATANUM

    # normalize after matching length
    x_model = _pad_or_crop_time(x, model_len)        # (N,model_len,19)
    std = np.std(x_model, axis=1, keepdims=True) + 1e-8
    x_n = x_model / std

    model_19 = RNN_lstm_19ch_shared(model_len, base_model_1ch=base, n_channels=N_CHANNELS)

    y_n = model_19.predict(x_n, batch_size=64, verbose=1)  # (N,model_len,19)
    y_model = y_n * std

    # back to TUAR length 500
    y = _pad_or_crop_time(y_model, DATANUM)          # (N,500,19)
    y = np.transpose(y, (0, 2, 1))                   # (N,19,500)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUT_PATH, y)
    print(f"Loaded base from: {source}")
    print(f"Base model length: {model_len}")
    print(f"Saved: {OUT_PATH}")
    print(f"Shape: {y.shape}")


if __name__ == "__main__":
    main()