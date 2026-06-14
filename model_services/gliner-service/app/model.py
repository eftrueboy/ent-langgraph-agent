import torch
from gliner import GLiNER
from .config import MODEL_NAME, DEVICE


class GLiNERModel:
    def __init__(self):
        print("[GLiNER] loading model ...")

        self.model = GLiNER.from_pretrained(MODEL_NAME)
        self.model.to(DEVICE)

        torch.set_num_threads(8)

        print("[GLiNER] model loaded OK")

    def predict(self, text, labels):
        return self.model.predict_entities(text, labels)


# =========================
# ❗关键改动：不在 import 时初始化
# =========================

gliner_model = None


def get_model():
    """
    lazy singleton
    """
    global gliner_model

    if gliner_model is None:
        gliner_model = GLiNERModel()

    return gliner_model
    