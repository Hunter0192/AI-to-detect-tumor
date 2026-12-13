"""Slot A, Task 2: LKA-GAB U-Net (PSO_2 setting, BRISC 2025), TensorFlow / Keras 3.

The file is weights-only (final.weights.h5), so the architecture is rebuilt here with the
same code as the training notebook (Task2_Kaggle_FullSize_Check.ipynb, full_worker.py) and
the hyper-parameters from final_config.json. The model was trained in mixed precision, which
adds float32 up-sampling layers ("bilinear_f32"); they are rebuilt the same way so every
layer name matches the saved weights. Input: grayscale 256x256, scaled to 0..1.
TensorFlow is imported inside load(), never at module import."""
import json

import cv2
import numpy as np

from models.base import SegModel

GAB_SETS = [(1, 2, 5, 7), (1, 2, 3, 4), (1, 3, 6, 9)]


def build_inference_model(tf, widths, hp, size, up_mode="bilinear_f32"):
    layers, Model = tf.keras.layers, tf.keras.Model

    class LargeKernelAttention(layers.Layer):
        def __init__(self, channels, **kw):
            super().__init__(**kw)
            self.dw = layers.DepthwiseConv2D(5, padding="same")
            self.dw_d = layers.DepthwiseConv2D(7, padding="same", dilation_rate=3)
            self.pw = layers.Conv2D(channels, 1)

        def call(self, x):
            return x * self.pw(self.dw_d(self.dw(x)))

    class GroupAggregationBridge(layers.Layer):
        def __init__(self, channels, dilations, up_mode, **kw):
            super().__init__(**kw)
            self.up_mode = up_mode
            self.pre = layers.Conv2D(channels, 1)
            self.up = layers.UpSampling2D(2, interpolation="bilinear",
                                          dtype="float32" if up_mode == "bilinear_f32" else None)
            self.norms = [layers.LayerNormalization(epsilon=1e-6) for _ in dilations]
            self.dws = [layers.DepthwiseConv2D(3, padding="same", dilation_rate=d) for d in dilations]
            self.tail_norm = layers.LayerNormalization(epsilon=1e-6)
            self.tail = layers.Conv2D(channels, 1)

        def call(self, inputs):
            xh, xl, mask = inputs
            xh = self.pre(xh)
            xh = tf.cast(self.up(tf.cast(xh, tf.float32)), xl.dtype) if self.up_mode == "bilinear_f32" else self.up(xh)
            hs, ls = tf.split(xh, 4, axis=-1), tf.split(xl, 4, axis=-1)
            groups = [dw(norm(tf.concat([h, l, mask], axis=-1))) for h, l, norm, dw in zip(hs, ls, self.norms, self.dws)]
            return self.tail(self.tail_norm(tf.concat(groups, axis=-1)))

    def upsample(x, f, name):
        if up_mode == "bilinear_f32":
            x = layers.Activation("linear", dtype="float32", name=f"{name}_to_f32")(x)
            return layers.UpSampling2D(f, interpolation="bilinear", dtype="float32", name=name)(x)
        return layers.UpSampling2D(f, interpolation="bilinear", name=name)(x)

    def plain_block(x, c, name):
        for k in range(2):
            x = layers.Conv2D(c, 3, padding="same", use_bias=False, name=f"{name}_conv{k}")(x)
            x = layers.BatchNormalization(name=f"{name}_bn{k}")(x)
            x = layers.Activation("relu", name=f"{name}_relu{k}")(x)
        return x

    def lka_block(x, c, name):
        x = layers.Conv2D(c, 3, padding="same", use_bias=False, name=f"{name}_conv")(x)
        x = layers.BatchNormalization(name=f"{name}_bn0")(x)
        x = layers.Activation("relu", name=f"{name}_relu")(x)
        s = x
        y = layers.Conv2D(c, 1, name=f"{name}_proj1")(x)
        y = layers.Activation("gelu", name=f"{name}_gelu")(y)
        y = LargeKernelAttention(c, name=f"{name}_lka")(y)
        y = layers.Conv2D(c, 1, name=f"{name}_proj2")(y)
        return layers.BatchNormalization(name=f"{name}_bn1")(layers.Add(name=f"{name}_res")([s, y]))

    W = widths
    L = len(W) - 1
    lka_levels = set(range(hp["lka_from_level"], L + 1))
    dil, drop = GAB_SETS[hp["gab_dilation_set"]], hp["dropout"]
    blk = lambda x, c, lv, n: lka_block(x, c, n) if lv in lka_levels else plain_block(x, c, n)
    inp = layers.Input((size, size, 1))
    skips, x = [], inp
    for i in range(L):
        x = blk(x, W[i], i, f"enc{i}"); skips.append(x); x = layers.MaxPooling2D(name=f"pool{i}")(x)
    x = blk(x, W[L], L, "bottleneck")
    if drop >= 0.01:
        x = layers.SpatialDropout2D(drop, name="drop_bottleneck")(x)
    deeper = x
    for i in reversed(range(L)):
        x = upsample(x, 2, f"up{i}")
        x = layers.Conv2D(W[i], 1, name=f"up{i}_proj")(x)
        logits = layers.Conv2D(1, 1, name=f"ds{i}_head")(x)
        skip = GroupAggregationBridge(W[i], dil, up_mode, name=f"gab{i}")([deeper, skips[i], logits])
        deeper = skip
        x = layers.Add(name=f"fuse{i}")([x, skip])
        x = blk(x, W[i], i, f"dec{i}")
        if drop >= 0.01 and i >= 1:
            x = layers.SpatialDropout2D(drop, name=f"drop_dec{i}")(x)
    main = layers.Activation("sigmoid", dtype="float32", name="main")(layers.Conv2D(1, 1, name="final_conv")(x))
    return Model(inp, main)


class LkaGabUNetModel(SegModel):
    name = "LKA-GAB U-Net"
    framework = "tensorflow"

    def __init__(self, config: str = None, threshold: float = 0.5):
        self.config_path = config
        self.threshold = threshold
        self.size = 256
        self.model = None

    def load(self, path):
        with open(self.config_path, encoding="utf-8") as f:
            cfg = json.load(f)
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        self._tf = tf
        self.size = int(cfg.get("size", 256))
        self.model = build_inference_model(tf, cfg["widths"], cfg["hp"], self.size)
        self.model.load_weights(path)
        self._fn = tf.function(lambda x: self.model(x, training=False), reduce_retracing=True)
        self.device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"

    def warmup(self):
        self._fn(self._tf.zeros((1, self.size, self.size, 1), self._tf.float32))

    def predict(self, image, clicks=None):
        tf = self._tf
        gray = self.to_gray(image)
        h, w = gray.shape
        # same preprocessing as training: TF bilinear resize, round, clip to uint8, /255
        x = tf.image.resize(tf.convert_to_tensor(gray[None, ..., None]), [self.size, self.size], method="bilinear")
        x = tf.cast(tf.cast(tf.clip_by_value(tf.round(x), 0, 255), tf.uint8), tf.float32) / 255.0
        prob = self._fn(x).numpy()[0, ..., 0].astype(np.float32)
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        return (prob > self.threshold).astype(np.uint8)
