"""TensorFlow 2 + OpenCV Haar Cascade Facial Recognition Pipeline (Mixture Method 2)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# Silence noisy TF oneDNN/INFO logs and guard inaccessible user ~/.keras in restricted envs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
if "KERAS_HOME" not in os.environ:
    _user_keras = Path.home() / ".keras" / "keras.json"
    if _user_keras.exists():
        try:
            _user_keras.read_bytes()
        except OSError:
            os.environ["KERAS_HOME"] = str(
                Path(__file__).resolve().parents[1] / "outputs" / ".keras"
            )

from nn_scratch.face import make_synthetic_faces  # noqa: E402


def detect_faces_with_dims_opencv(
    raw_bytes: bytes,
) -> tuple[int, int, list[tuple[int, int, int, int]]]:
    """Return (frame_width, frame_height, list of (x, y, w, h) face bounding boxes)."""
    import cv2
    import numpy as np

    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        return 0, 0, []
    h, w = bgr.shape[:2]
    if not hasattr(cv2, "CascadeClassifier"):
        return int(w), int(h), []
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if not os.path.exists(cascade_path):
        return int(w), int(h), []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    detector = cv2.CascadeClassifier(cascade_path)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
    boxes = sorted(
        [(int(x), int(y), int(bw), int(bh)) for (x, y, bw, bh) in faces],
        key=lambda r: r[2] * r[3],
        reverse=True,
    )
    return int(w), int(h), boxes


def detect_face_bbox_opencv(raw_bytes: bytes) -> tuple[int, int, int, int] | None:
    """Detect the largest frontal face bounding box (x, y, w, h) via OpenCV Haar Cascade."""
    _, _, boxes = detect_faces_with_dims_opencv(raw_bytes)
    return boxes[0] if boxes else None


class FacePipelineTF:
    """Keras CNN Embedding model trained with Cosine Contrastive Metric Learning."""

    def __init__(self, image_size: int = 24, emb_dim: int = 16) -> None:
        import tensorflow as tf

        self.tf = tf
        self.image_size = image_size
        self.emb_dim = emb_dim
        self.model = self._build_encoder()
        self.gallery: dict[str, list[float]] = {}
        self.names: list[str] = []

    def _build_encoder(self):
        tf = self.tf
        inp = tf.keras.Input(shape=(self.image_size, self.image_size, 3))
        x = tf.keras.layers.Conv2D(12, 3, padding="same", activation="relu")(inp)
        x = tf.keras.layers.MaxPooling2D(2)(x)
        x = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dense(self.emb_dim)(x)
        out = tf.keras.layers.UnitNormalization(axis=-1)(x)
        return tf.keras.Model(inp, out, name="FaceNetLiteTF")

    def train_synthetic(self, epochs: int = 24, seed: int = 42) -> dict[str, Any]:
        import numpy as np

        tf = self.tf
        tf.random.set_seed(seed)
        imgs_chw, labels, names = make_synthetic_faces(
            samples_per_id=8, size=self.image_size, noise=0.04, seed=seed
        )
        # Convert (N, 3, H, W) -> (N, H, W, 3) channels-last for TensorFlow Conv2D
        x_nhwc = np.transpose(np.array(imgs_chw, dtype=np.float32), (0, 2, 3, 1))
        y_arr = np.array(labels, dtype=np.int32)

        by_id = {pid: np.where(y_arr == pid)[0] for pid in range(len(names))}
        rng = np.random.default_rng(seed)
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.005)

        losses: list[float] = []
        for _ in range(epochs):
            pa, pb, same = [], [], []
            for pid in range(len(names)):
                pool = by_id[pid]
                for _ in range(2):
                    i1, i2 = rng.choice(pool, size=2, replace=False)
                    pa.append(x_nhwc[i1])
                    pb.append(x_nhwc[i2])
                    same.append(1.0)

                    other = int(rng.choice([k for k in range(len(names)) if k != pid]))
                    pa.append(x_nhwc[int(rng.choice(pool))])
                    pb.append(x_nhwc[int(rng.choice(by_id[other]))])
                    same.append(0.0)

            xa = tf.convert_to_tensor(np.stack(pa))
            xb = tf.convert_to_tensor(np.stack(pb))
            ys = tf.convert_to_tensor(np.array(same, dtype=np.float32))

            with tf.GradientTape() as tape:
                ea = self.model(xa, training=True)
                eb = self.model(xb, training=True)
                sims = tf.reduce_sum(ea * eb, axis=-1)
                pos_loss = ys * tf.square(1.0 - sims)
                neg_loss = (1.0 - ys) * tf.square(tf.nn.relu(sims - 0.2))
                loss = tf.reduce_mean(pos_loss + neg_loss)
            grads = tape.gradient(loss, self.model.trainable_variables)
            optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
            losses.append(round(float(loss.numpy()), 4))

        embs = self.model(x_nhwc, training=False).numpy()
        sim_mat = embs @ embs.T
        same_sims, diff_sims = [], []
        for i in range(len(y_arr)):
            for j in range(i + 1, len(y_arr)):
                if y_arr[i] == y_arr[j]:
                    same_sims.append(float(sim_mat[i, j]))
                else:
                    diff_sims.append(float(sim_mat[i, j]))

        self.names = names
        self.gallery = {name: embs[by_id[pid][0]].tolist() for pid, name in enumerate(names)}
        return {
            "tf_version": tf.__version__,
            "params": int(self.model.count_params()),
            "losses": losses,
            "mean_same_sim": round(sum(same_sims) / max(1, len(same_sims)), 4),
            "mean_diff_sim": round(sum(diff_sims) / max(1, len(diff_sims)), 4),
            "names": names,
        }

    def embed_chw(self, img_chw: list[list[list[float]]]) -> list[float]:
        import numpy as np

        nhwc = np.transpose(np.array([img_chw], dtype=np.float32), (0, 2, 3, 1))
        return self.model(nhwc, training=False).numpy()[0].tolist()
