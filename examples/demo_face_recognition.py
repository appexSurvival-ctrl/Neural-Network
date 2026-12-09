"""Demo 6: Hybrid Facial Recognition Pipeline (nn_scratch Pure Python vs TensorFlow 2)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_scratch import train_face_encoder_scratch  # noqa: E402
from tensorflow_pipeline.face_recognition_tf import FacePipelineTF  # noqa: E402


def main() -> None:
    print("1) Training pure-Python nn_scratch Siamese FaceEncoder...")
    scratch_model, s_stats = train_face_encoder_scratch(epochs=24, seed=42)
    print(
        f"   nn_scratch ({scratch_model.num_parameters():,} params) | "
        f"same_sim={s_stats['mean_same_sim']:.4f} vs diff_sim={s_stats['mean_diff_sim']:.4f}"
    )

    print("2) Training TensorFlow 2 Keras FaceNetLite encoder...")
    tf_pipe = FacePipelineTF(image_size=24, emb_dim=16)
    tf_stats = tf_pipe.train_synthetic(epochs=24, seed=42)
    print(
        f"   TensorFlow {tf_stats['tf_version']} ({tf_stats['params']:,} params) | "
        f"same_sim={tf_stats['mean_same_sim']:.4f} vs diff_sim={tf_stats['mean_diff_sim']:.4f}"
    )


if __name__ == "__main__":
    main()
