"""TensorFlow + OpenCV facial recognition pipeline package."""

from .face_recognition_tf import (
    FacePipelineTF,
    detect_face_bbox_opencv,
    detect_faces_with_dims_opencv,
)

__all__ = ["FacePipelineTF", "detect_face_bbox_opencv", "detect_faces_with_dims_opencv"]
