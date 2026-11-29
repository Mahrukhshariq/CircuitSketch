"""CircuitSketch demo: upload a photo/scan of a hand-drawn circuit, see detected symbols.

Run locally:   python app/app.py --model models/y11s_1024.pt
Run in Colab:  python app/app.py --model models/y11s_1024.pt --share   (gives a public link)
"""
import argparse
from collections import Counter

import gradio as gr
from PIL import ImageOps
from ultralytics import YOLO


def build(model_path, imgsz):
    model = YOLO(model_path)

    def detect(image, conf):
        if image is None:
            return None, []
        image = ImageOps.exif_transpose(image).convert("RGB")   # phone photos: fix rotation
        res = model.predict(image, imgsz=imgsz, conf=conf, verbose=False)[0]
        plotted = res.plot(line_width=2, font_size=12)[:, :, ::-1]  # BGR -> RGB
        counts = Counter(res.names[int(c)] for c in res.boxes.cls)
        table = [[k, v] for k, v in sorted(counts.items(), key=lambda kv: -kv[1])]
        table.append(["TOTAL", sum(counts.values())])
        return plotted, table

    with gr.Blocks(title="CircuitSketch") as demo:
        gr.Markdown("# CircuitSketch\nDetect component symbols in a hand-drawn circuit diagram "
                    "(17 classes, fine-tuned YOLO). CS4045 Deep Learning for Perception.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Circuit diagram (photo or scan)")
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold")
                btn = gr.Button("Detect symbols", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Detections")
                out_tab = gr.Dataframe(headers=["Symbol", "Count"], label="Symbols found")
        btn.click(detect, [inp, conf], [out_img, out_tab])
        inp.upload(detect, [inp, conf], [out_img, out_tab])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best.pt")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build(a.model, a.imgsz).launch(share=a.share)
