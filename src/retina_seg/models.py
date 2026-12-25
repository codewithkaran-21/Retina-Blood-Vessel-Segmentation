"""Segmentation model architectures: fixed U-Net and Residual Attention U-Net."""

from __future__ import annotations

from tensorflow.keras import layers, models


def _group_norm(num_filters: int, name: str):
    """GroupNormalization layer immune to small-batch train/eval drift."""
    groups = 8
    while groups > 1 and num_filters % groups != 0:
        groups -= 1
    return layers.GroupNormalization(groups=groups, name=name)


def conv_block(inputs, num_filters: int, dropout_rate: float = 0.0, name: str | None = None):
    """Standard double 3x3 Conv -> GroupNorm -> ReLU block (fixes broken skip overwrite & small-batch BN)."""
    prefix = f"{name}_" if name else ""
    x = layers.Conv2D(num_filters, (3, 3), padding="same", use_bias=False, name=f"{prefix}conv1")(inputs)
    x = _group_norm(num_filters, name=f"{prefix}gn1")(x)
    x = layers.Activation("relu", name=f"{prefix}relu1")(x)

    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name=f"{prefix}drop")(x)

    x = layers.Conv2D(num_filters, (3, 3), padding="same", use_bias=False, name=f"{prefix}conv2")(x)
    x = _group_norm(num_filters, name=f"{prefix}gn2")(x)
    x = layers.Activation("relu", name=f"{prefix}relu2")(x)
    return x


def residual_conv_block(inputs, num_filters: int, dropout_rate: float = 0.0, name: str | None = None):
    """Residual double 3x3 Conv block with GroupNorm and 1x1 projection shortcut."""
    prefix = f"{name}_" if name else ""
    x = layers.Conv2D(num_filters, (3, 3), padding="same", use_bias=False, name=f"{prefix}conv1")(inputs)
    x = _group_norm(num_filters, name=f"{prefix}gn1")(x)
    x = layers.Activation("relu", name=f"{prefix}relu1")(x)

    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name=f"{prefix}drop")(x)

    x = layers.Conv2D(num_filters, (3, 3), padding="same", use_bias=False, name=f"{prefix}conv2")(x)
    x = _group_norm(num_filters, name=f"{prefix}gn2")(x)

    shortcut = inputs
    if inputs.shape[-1] != num_filters:
        shortcut = layers.Conv2D(num_filters, (1, 1), padding="same", use_bias=False, name=f"{prefix}proj")(inputs)
        shortcut = _group_norm(num_filters, name=f"{prefix}proj_gn")(shortcut)

    x = layers.Add(name=f"{prefix}add")([x, shortcut])
    x = layers.Activation("relu", name=f"{prefix}out_relu")(x)
    return x


def attention_gate(skip_features, gating_signal, inter_filters: int, name: str | None = None):
    """Additive attention gate (Oktay et al., 2018) highlighting fine vessel structures."""
    prefix = f"{name}_" if name else ""
    theta_x = layers.Conv2D(inter_filters, (1, 1), padding="same", use_bias=False, name=f"{prefix}theta")(skip_features)
    phi_g = layers.Conv2D(inter_filters, (1, 1), padding="same", use_bias=False, name=f"{prefix}phi")(gating_signal)

    add = layers.Add(name=f"{prefix}add")([theta_x, phi_g])
    act = layers.Activation("relu", name=f"{prefix}relu")(add)
    psi = layers.Conv2D(1, (1, 1), padding="same", activation="sigmoid", name=f"{prefix}psi")(act)
    return layers.Multiply(name=f"{prefix}mul")([skip_features, psi])


def encoder_block(inputs, num_filters: int, dropout_rate: float = 0.0, name: str = "enc"):
    """Encoder stage returning (skip_features, downsampled_features)."""
    x = conv_block(inputs, num_filters, dropout_rate=dropout_rate, name=name)
    p = layers.MaxPool2D((2, 2), name=f"{name}_pool")(x)
    return x, p


def decoder_block(inputs, skip_features, num_filters: int, dropout_rate: float = 0.0, name: str = "dec"):
    """Decoder stage: upsample -> concatenate skip -> double 3x3 conv block."""
    x = layers.Conv2DTranspose(num_filters, (2, 2), strides=2, padding="same", name=f"{name}_up")(inputs)
    x = layers.Concatenate(name=f"{name}_concat")([x, skip_features])
    x = conv_block(x, num_filters, dropout_rate=dropout_rate, name=name)
    return x


def build_unet(
    input_shape: tuple[int, int, int] = (512, 512, 3),
    base_filters: int = 32,
    dropout_rate: float = 0.1,
) -> models.Model:
    """Build a properly connected 4-stage U-Net for binary vessel segmentation."""
    inputs = layers.Input(input_shape, name="input_image")

    f = base_filters
    s1, p1 = encoder_block(inputs, f, dropout_rate=dropout_rate * 0.5, name="enc1")
    s2, p2 = encoder_block(p1, f * 2, dropout_rate=dropout_rate * 0.5, name="enc2")
    s3, p3 = encoder_block(p2, f * 4, dropout_rate=dropout_rate, name="enc3")
    s4, p4 = encoder_block(p3, f * 8, dropout_rate=dropout_rate, name="enc4")

    b1 = conv_block(p4, f * 16, dropout_rate=dropout_rate, name="bottleneck")

    d1 = decoder_block(b1, s4, f * 8, dropout_rate=dropout_rate, name="dec1")
    d2 = decoder_block(d1, s3, f * 4, dropout_rate=dropout_rate, name="dec2")
    d3 = decoder_block(d2, s2, f * 2, dropout_rate=dropout_rate * 0.5, name="dec3")
    d4 = decoder_block(d3, s1, f, dropout_rate=dropout_rate * 0.5, name="dec4")

    outputs = layers.Conv2D(1, (1, 1), padding="same", activation="sigmoid", name="vessel_mask")(d4)
    return models.Model(inputs, outputs, name="UNet")


def build_attention_resunet(
    input_shape: tuple[int, int, int] = (512, 512, 3),
    base_filters: int = 32,
    dropout_rate: float = 0.15,
) -> models.Model:
    """Build a 4-stage Residual Attention U-Net optimized for thin retinal vessels."""
    inputs = layers.Input(input_shape, name="input_image")
    f = base_filters

    # Encoder
    s1 = residual_conv_block(inputs, f, dropout_rate=dropout_rate * 0.5, name="res_enc1")
    p1 = layers.MaxPool2D((2, 2), name="res_enc1_pool")(s1)

    s2 = residual_conv_block(p1, f * 2, dropout_rate=dropout_rate * 0.5, name="res_enc2")
    p2 = layers.MaxPool2D((2, 2), name="res_enc2_pool")(s2)

    s3 = residual_conv_block(p2, f * 4, dropout_rate=dropout_rate, name="res_enc3")
    p3 = layers.MaxPool2D((2, 2), name="res_enc3_pool")(s3)

    s4 = residual_conv_block(p3, f * 8, dropout_rate=dropout_rate, name="res_enc4")
    p4 = layers.MaxPool2D((2, 2), name="res_enc4_pool")(s4)

    # Bottleneck
    b = residual_conv_block(p4, f * 16, dropout_rate=dropout_rate, name="res_bottleneck")

    # Decoder with attention gates
    def _up_stage(x, skip, filters: int, drop: float, stage_name: str):
        g = layers.Conv2DTranspose(filters, (2, 2), strides=2, padding="same", name=f"{stage_name}_up")(x)
        att_skip = attention_gate(skip, g, max(filters // 2, 8), name=f"{stage_name}_att")
        cat = layers.Concatenate(name=f"{stage_name}_concat")([g, att_skip])
        return residual_conv_block(cat, filters, dropout_rate=drop, name=stage_name)

    d1 = _up_stage(b, s4, f * 8, dropout_rate, "res_dec1")
    d2 = _up_stage(d1, s3, f * 4, dropout_rate, "res_dec2")
    d3 = _up_stage(d2, s2, f * 2, dropout_rate * 0.5, "res_dec3")
    d4 = _up_stage(d3, s1, f, dropout_rate * 0.5, "res_dec4")

    outputs = layers.Conv2D(1, (1, 1), padding="same", activation="sigmoid", name="vessel_mask")(d4)
    return models.Model(inputs, outputs, name="AttentionResUNet")


def build_model(
    architecture: str,
    input_shape: tuple[int, int, int] = (512, 512, 3),
    base_filters: int = 32,
    dropout_rate: float = 0.1,
) -> models.Model:
    """Factory function returning the configured segmentation model."""
    if architecture == "unet":
        return build_unet(input_shape=input_shape, base_filters=base_filters, dropout_rate=dropout_rate)
    if architecture == "attention_resunet":
        return build_attention_resunet(
            input_shape=input_shape, base_filters=base_filters, dropout_rate=dropout_rate
        )
    raise ValueError(f"Unknown architecture: {architecture}")
