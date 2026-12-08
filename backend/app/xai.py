import threading

import cv2
import numpy as np
import torch


_XAI_LOCK = threading.Lock()
_FEATURE_LAYER_INDEX = 22


def predict_with_eigencam(detector, image, output_path, conf=0.25):
    """
    Run YOLO inference and generate an EigenCAM-style
    feature-activation visualization from layer 22.

    This is a visual diagnostic, not a causal explanation.
    """
    activations = []

    model = getattr(detector, "model", None)
    layers = getattr(model, "model", None)

    if layers is None or len(layers) <= _FEATURE_LAYER_INDEX:
        result = detector.predict(
            source=image, conf=conf, verbose=False
        )[0]
        return result, False

    layer = layers[_FEATURE_LAYER_INDEX]

    def capture_activation(module, inputs, output):
        value = output

        if isinstance(value, (tuple, list)):
            value = next(
                (item for item in value if isinstance(item, torch.Tensor)),
                None
            )

        if isinstance(value, torch.Tensor):
            activations.append(value.detach().float().cpu())

    # Protect the shared YOLO model from overlapping hook registrations.
    with _XAI_LOCK:
        handle = layer.register_forward_hook(capture_activation)

        try:
            result = detector.predict(
                source=image,
                conf=conf,
                verbose=False
            )[0]
        finally:
            handle.remove()

    if not activations:
        return result, False

    try:
        activation = activations[-1]

        if activation.ndim == 4:
            activation = activation[0]

        if activation.ndim != 3:
            return result, False

        activation_np = activation.numpy()
        channels, height, width = activation_np.shape

        # Principal-component projection across feature channels.
        features = activation_np.reshape(channels, -1).T
        features = np.nan_to_num(features)
        features -= features.mean(axis=0, keepdims=True)

        if features.shape[0] < 2:
            return result, False

        u, singular_values, _ = np.linalg.svd(
            features,
            full_matrices=False
        )

        scores = u[:, 0] * singular_values[0]

        # Keep the component orientation consistent with mean activation.
        reference = activation_np.mean(axis=0).reshape(-1)

        if np.std(scores) > 0 and np.std(reference) > 0:
            correlation = np.corrcoef(scores, reference)[0, 1]
            if np.isfinite(correlation) and correlation < 0:
                scores = -scores

        cam = np.maximum(scores.reshape(height, width), 0)

        if float(cam.max() - cam.min()) < 1e-8:
            cam = np.abs(scores.reshape(height, width))

        cam = cv2.normalize(
            cam, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)

        cam = cv2.resize(
            cam,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )

        heatmap = cv2.applyColorMap(
            cam,
            cv2.COLORMAP_TURBO
        )

        overlay = cv2.addWeighted(
            image, 0.55, heatmap, 0.45, 0
        )

        cv2.putText(
            overlay,
            "EigenCAM - Feature Activation",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        if not cv2.imwrite(output_path, overlay):
            return result, False

        return result, True

    except Exception as exc:
        print(f"EigenCAM generation warning: {exc}")
        return result, False
