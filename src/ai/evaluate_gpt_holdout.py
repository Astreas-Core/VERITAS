import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from PIL import Image
from src.ai.inference import VeritasInference


def main():
    svc = VeritasInference()
    hold = pd.read_csv(PROJECT_ROOT / "dataset/image_detection/splits/gpt_holdout_test.csv")

    print("\nUNSEEN GPT-IMAGE-1 & DALLE3 HOLDOUT:")
    for gen, grp in hold.groupby("generator"):
        correct = 0
        for _, r in grp.iterrows():
            with Image.open(r["image_path"]) as im:
                res = svc.predict(im, include_heatmap=False)
            true = "AI_GENERATED" if r["label"] == "ai_generated" else "REAL"
            correct += int(res["prediction"] == true)
        print(f"  {gen:<14}: {correct}/{len(grp)} ({correct / len(grp) * 100:.2f}%)")

    user_imgs = [
        r"C:/Users/DHANVESH/.gemini/antigravity/brain/9ca05a16-2304-4fee-a7ad-a925e60baa79/.user_uploaded/media_1798281147987_19d2baa7.jpg",
        r"C:/Users/DHANVESH/.gemini/antigravity/brain/9ca05a16-2304-4fee-a7ad-a925e60baa79/.user_uploaded/media_1798281164917_cde4dd3d.jpg",
        r"C:/Users/DHANVESH/.gemini/antigravity/brain/9ca05a16-2304-4fee-a7ad-a925e60baa79/.user_uploaded/media_1798281165021_550eee73.jpg",
        r"C:/Users/DHANVESH/.gemini/antigravity/brain/9ca05a16-2304-4fee-a7ad-a925e60baa79/.user_uploaded/media_1798281165111_cca85069.jpg",
    ]
    print("\nUSER CHATGPT SCREENSHOTS (450px PNG/Resized, NO METADATA):")
    for i, p in enumerate(user_imgs, 1):
        path = Path(p)
        if not path.exists():
            continue
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            s = 450.0 / min(w, h)
            shot = im.resize((int(w * s), int(h * s)), Image.BICUBIC)
            r = svc.predict(shot, include_heatmap=False)
            print(f"  Image #{i}: {r['prediction']} | AI={r['ai_probability']}% | models={r['models']}")


if __name__ == "__main__":
    main()
