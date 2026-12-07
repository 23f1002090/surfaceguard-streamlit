
"""
SurfaceGuard AI - Streamlit demo
IIT Madras DL & GenAI Project T3-2026
Vipul Vijaykumar Ghodake - 23F1002090

Run locally:
pip install -r requirements.txt
streamlit run streamlit_app.py

Model weights are loaded from the local weights folder if available.
Otherwise, they are downloaded from the Hugging Face model repository.
"""

import os
import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


# --------------------------------------------------
# Hugging Face model configuration
# --------------------------------------------------

HF_REPO = "VipulG-Code/surfaceguard-weights"
WEIGHTS_NAME = "resnet34_unet_gate_tta.pt"

H, W = 128, 800

DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
NC = 4

ENC = {
    "resnet34": ("resnet34", "ResNet34_Weights", [64, 64, 128, 256, 512]),
    "resnet50": ("resnet50", "ResNet50_Weights", [64, 256, 512, 1024, 2048])
}

# Tuned gate / pixel threshold / minimum component area per class
# False-positive weight = 2
# Public leaderboard score = 0.6447

CFG = {
    "defect_a": {"gate": 0.3, "thr": 0.5, "min_area": 100},
    "defect_b": {"gate": 0.3, "thr": 0.5, "min_area": 300},
    "defect_c": {"gate": 0.2, "thr": 0.3, "min_area": 100},
    "defect_d": {"gate": 0.2, "thr": 0.4, "min_area": 600}
}


# --------------------------------------------------
# Model architecture
# --------------------------------------------------

def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),

        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True)
    )


class ResNetUNetCls(nn.Module):
    """
    Returns:
    - Segmentation logits [B, 4, H, W]
    - Image-level defect-present logits [B, 4]
    """

    def __init__(self, encoder="resnet34", scale=1, pretrained=True):
        super().__init__()

        fn, wn, ch = ENC[encoder]

        weights = (
            getattr(torchvision.models, wn).IMAGENET1K_V1
            if pretrained else None
        )

        r = getattr(torchvision.models, fn)(weights=weights)

        conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        conv1.weight.data = r.conv1.weight.data.sum(dim=1, keepdim=True)

        self.stem = nn.Sequential(
            conv1,
            r.bn1,
            r.relu
        )

        self.pool = r.maxpool

        self.l1 = r.layer1
        self.l2 = r.layer2
        self.l3 = r.layer3
        self.l4 = r.layer4

        self.d3 = block(ch[4] + ch[3], 256)
        self.d2 = block(256 + ch[2], 128)
        self.d1 = block(128 + ch[1], 64)
        self.d0 = block(64 + ch[0], 64)

        self.seg = nn.Conv2d(64, NC, 1)

        self.cls = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(2 * ch[4], NC)
        )

        self.scale = scale

    @staticmethod
    def _up(x, ref):
        return F.interpolate(
            x,
            size=ref.shape[2:],
            mode="bilinear",
            align_corners=False
        )

    def forward(self, x):
        size = x.shape[2:]

        if self.scale != 1:
            x = F.interpolate(
                x,
                scale_factor=float(self.scale),
                mode="bilinear",
                align_corners=False
            )

        x = (x - 0.45) / 0.225

        x0 = self.stem(x)
        x1 = self.l1(self.pool(x0))
        x2 = self.l2(x1)
        x3 = self.l3(x2)
        x4 = self.l4(x3)

        c = self.cls(
            torch.cat(
                [
                    x4.mean(dim=(2, 3)),
                    x4.amax(dim=(2, 3))
                ],
                dim=1
            )
        )

        d = self.d3(torch.cat([self._up(x4, x3), x3], 1))
        d = self.d2(torch.cat([self._up(d, x2), x2], 1))
        d = self.d1(torch.cat([self._up(d, x1), x1], 1))
        d = self.d0(torch.cat([self._up(d, x0), x0], 1))

        d = F.interpolate(
            d,
            size=size,
            mode="bilinear",
            align_corners=False
        )

        return self.seg(d), c


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading the model ...")
def load_model():

    torch.set_num_threads(2)

    path = os.path.join("weights", WEIGHTS_NAME)

    # Download weights from Hugging Face if not available locally
    if not os.path.exists(path):

        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=HF_REPO,
            filename=WEIGHTS_NAME,
            repo_type="model"
        )

    model = ResNetUNetCls(
        encoder="resnet34",
        scale=1,
        pretrained=False
    )

    state_dict = torch.load(
        path,
        map_location="cpu"
    )

    model.load_state_dict(state_dict)

    return model.eval()


# --------------------------------------------------
# Remove small connected components
# --------------------------------------------------

def remove_small_components(mask, min_area):

    if min_area <= 0 or mask.sum() == 0:
        return mask

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8
    )

    keep = np.zeros(n, dtype=bool)

    keep[1:] = (
        stats[1:, cv2.CC_STAT_AREA] >= min_area
    )

    return keep[labels].astype(np.uint8)


# --------------------------------------------------
# Prediction with test-time augmentation
# --------------------------------------------------

@torch.no_grad()
def predict(model, gray):

    x = torch.from_numpy(
        gray.astype(np.float32) / 255.0
    )[None, None]

    P, Q = 0, 0

    # Identity, horizontal flip, vertical flip
    for dims in (None, [3], [2]):

        xi = x if dims is None else torch.flip(x, dims)

        s, c = model(xi)

        p = torch.sigmoid(s)

        P = P + (
            p if dims is None else torch.flip(p, dims)
        )

        Q = Q + torch.sigmoid(c)

    return (
        (P / 3)[0].numpy(),
        (Q / 3)[0].numpy()
    )


# --------------------------------------------------
# Streamlit application
# --------------------------------------------------

st.set_page_config(
    page_title="SurfaceGuard AI",
    layout="wide"
)

st.title(
    "SurfaceGuard AI: industrial surface anomaly segmentation"
)

st.write(
    "ResNet34 U-Net (ImageNet-pretrained, grayscale input) "
    "with an image-level gate, flip test-time augmentation "
    "and tuned threshold / minimum-area post-processing. "
    "Trained on the Kaggle SurfaceGuard competition data "
    "(public leaderboard score 0.6447 for this model; "
    "the ResNet34 + ResNet50 ensemble reached 0.6557). "
    "Upload a steel-strip image (about 128 x 800 pixels, "
    "e.g. from the competition's test folder)."
)

st.caption(
    "IIT Madras BS, Deep Learning & GenAI project T3-2026 "
    "- 23F1002090 - "
    "code: github.com/VipulG-code/DL-23F1002090-t32026"
)


# --------------------------------------------------
# Image upload and inference
# --------------------------------------------------

up = st.file_uploader(
    "Steel strip image",
    type=["png", "jpg", "jpeg", "bmp"]
)

if up is not None:

    gray = cv2.imdecode(
        np.frombuffer(up.read(), np.uint8),
        cv2.IMREAD_GRAYSCALE
    )

    if gray is None:
        st.error("The file could not be read as an image.")
        st.stop()

    # Resize image to model input dimensions
    gray = cv2.resize(
        gray,
        (W, H),
        interpolation=cv2.INTER_AREA
    )

    model = load_model()

    with st.spinner("Running the model (3 flip views) ..."):
        P, Q = predict(model, gray)

    st.subheader("Input")

    st.image(
        gray,
        caption=f"{W} x {H} grayscale"
    )

    found = []

    st.subheader("Predicted masks (red)")

    cols = st.columns(2)

    for c, d in enumerate(DEFECTS):

        mask = np.zeros((H, W), np.uint8)

        if Q[c] >= CFG[d]["gate"]:

            mask = remove_small_components(
                (P[c] > CFG[d]["thr"]).astype(np.uint8),
                CFG[d]["min_area"]
            )

        rgb = np.stack([gray] * 3, -1).astype(np.float32) / 255

        # Highlight predicted defect pixels in red
        rgb[mask == 1] = (
            0.45 * rgb[mask == 1]
            + 0.55 * np.array([1.0, 0.1, 0.1])
        )

        with cols[c % 2]:

            st.image(
                (rgb * 255).astype(np.uint8),
                caption=(
                    f"{d}: {int(mask.sum())} px, "
                    f"probability present {Q[c]:.2f}"
                )
            )

        if mask.any():
            found.append(d)

    # --------------------------------------------------
    # Results summary
    # --------------------------------------------------

    st.subheader("Summary")

    if found:
        st.success("Defects found: " + ", ".join(found))
    else:
        st.info("No defect predicted.")

    for c, d in enumerate(DEFECTS):

        st.write(
            f"**{d}**: probability that the defect is present "
            f"= {Q[c]:.2f} (gate {CFG[d]['gate']})"
        )

        st.progress(
            float(min(max(Q[c], 0.0), 1.0))
        )

else:

    st.info("Upload an image to start.")
