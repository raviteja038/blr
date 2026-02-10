import uuid
import math
from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, flash
import torch

from model_utils import build_model, predict_topk_patches

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "models" / "hematovision.pth"
UPLOAD_DIR = APP_DIR / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

CLASS_LABELS = {
    "ig": "Immature Granulocyte (IG)",
    "neutrophil": "Neutrophil",
    "eosinophil": "Eosinophil",
    "basophil": "Basophil",
    "lymphocyte": "Lymphocyte",
    "monocyte": "Monocyte",
    "erythroblast": "Erythroblast",
    "platelet": "Platelet",
}

# Patch settings (helps smear images)
PATCHES = 25
CROP_SIZE = 224

# Reject non-blood images
CONF_THRESHOLD = 0.60
ENTROPY_THRESHOLD = 1.75

app = Flask(__name__)
app.secret_key = "hematovision_secret_key"


def load_model():
    if not MODEL_PATH.exists():
        return None, None, "cpu"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(MODEL_PATH, map_location=device)
    classes = ckpt["classes"]

    model = build_model(len(classes))
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, classes, device


def approx_entropy_from_topk(topk_list):
    eps = 1e-9
    probs = [max(eps, min(1.0, float(p))) for _, p in topk_list]
    remaining = max(eps, 1.0 - sum(probs))
    H = 0.0
    for p in probs:
        H += -p * math.log(p)
    H += -remaining * math.log(remaining)
    return H


model, classes, device = load_model()


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", model_exists=MODEL_PATH.exists())


@app.route("/predict", methods=["POST"])
def predict_route():
    global model, classes, device

    try:
        if model is None:
            flash("Model not found. Train first: python train.py")
            return redirect(url_for("index"))

        if "image" not in request.files:
            flash("No file uploaded.")
            return redirect(url_for("index"))

        f = request.files["image"]
        if f.filename == "":
            flash("No file selected.")
            return redirect(url_for("index"))

        ext = Path(f.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            flash("Invalid file type. Upload JPG/PNG/WebP/BMP/TIFF.")
            return redirect(url_for("index"))

        save_name = f"{uuid.uuid4().hex}{ext}"
        save_path = UPLOAD_DIR / save_name
        f.save(str(save_path))

        # ✅ Patch-based prediction (smear-friendly)
        pred, conf, top3 = predict_topk_patches(
            model,
            str(save_path),
            classes,
            device=device,
            topk=3,
            crop_size=CROP_SIZE,
            n_patches=PATCHES
        )

        H = approx_entropy_from_topk(top3)

        # ✅ Reject non-blood images (NO predictions shown)
        if (conf < CONF_THRESHOLD) or (H > ENTROPY_THRESHOLD):
            return render_template(
                "result.html",
                image_url=url_for("static", filename=f"uploads/{save_name}"),
                pred="Not a blood cell image — Please upload a blood cell microscope image",
                conf=None,
                top3=[],
                rejected=True
            )

        pred_disp = CLASS_LABELS.get(pred, pred)
        top3_disp = [(CLASS_LABELS.get(n, n), p) for n, p in top3]

        return render_template(
            "result.html",
            image_url=url_for("static", filename=f"uploads/{save_name}"),
            pred=pred_disp,
            conf=conf,
            top3=top3_disp,
            rejected=False
        )

    except Exception as e:
        flash(f"Prediction failed: {e}")
        return redirect(url_for("index"))


@app.route("/reload-model", methods=["GET"])
def reload_model():
    global model, classes, device
    model, classes, device = load_model()
    flash("Model reloaded.")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)
