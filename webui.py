import os
import math
import traceback

import cv2
import numpy as np
import gradio as gr
from PIL import Image as PILImage

try:
    import onnxruntime
except ImportError: 
    onnxruntime = None


ALIVE_CLASS_ID = 0
DEAD_CLASS_ID = 1
ALIVE_COLOR = (52, 199, 89) 
DEAD_COLOR = (255, 59, 48) 

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "model.onnx")


class YOLO26ONNXPredictor:
    def __init__(self, model_path, input_size=640):
        if onnxruntime is None:
            raise RuntimeError("未安装 onnxruntime，请先执行: pip install onnxruntime")
        self.input_size = input_size
        self.session = onnxruntime.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _letterbox(self, image):
        h, w = image.shape[:2]
        scale = min(self.input_size / h, self.input_size / w)
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        top = (self.input_size - new_h) // 2
        left = (self.input_size - new_w) // 2
        canvas[top: top + new_h, left: left + new_w] = resized
        return canvas, scale, top, left

    def predict(self, image_rgb, conf_threshold=0.5):
        """
        image_rgb: HxWx3 的 RGB numpy 数组 (uint8)
        返回: (detections: list[dict], annotated_image_rgb: numpy 数组)
        """
        if image_rgb is None:
            raise ValueError("未提供图像")
        if image_rgb.ndim == 2:  # 灰度图兜底转 3 通道
            image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2RGB)
        if image_rgb.shape[2] == 4:  # 带 alpha 通道兜底
            image_rgb = image_rgb[:, :, :3]

        img0 = np.ascontiguousarray(image_rgb)
        img, scale, top, left = self._letterbox(img0)
        img_input = img.transpose(2, 0, 1).astype(np.float32) / 255.0
        img_input = np.expand_dims(img_input, axis=0)

        outputs = self.session.run([self.output_name], {self.input_name: img_input})[0]

        detections = []
        for det in outputs[0]:
            x1, y1, x2, y2, score, class_id = det
            if score < conf_threshold:
                continue
            x1, y1, x2, y2 = x1 - left, y1 - top, x2 - left, y2 - top
            x1, y1, x2, y2 = x1 / scale, y1 / scale, x2 / scale, y2 / scale
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img0.shape[1], x2), min(img0.shape[0], y2)
            detections.append({
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "score": float(score),
                "class_id": int(class_id),
            })

        annotated = img0.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color = ALIVE_COLOR if det["class_id"] == ALIVE_CLASS_ID else DEAD_COLOR
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        return detections, annotated


predictor_state = {"model": None, "path": None}


def load_model(model_path):
    try:
        predictor_state["model"] = YOLO26ONNXPredictor(model_path)
        predictor_state["path"] = model_path
        return f"✅ 模型已自动加载：`{os.path.basename(model_path)}`"
    except Exception as e:
        predictor_state["model"] = None
        return (f"❌ 模型加载失败：{e}\n\n"
                f"请确认 **best.onnx** 文件已放置在脚本所在目录："
                f"`{BASE_DIR}`，然后重启程序。")


INITIAL_MODEL_STATUS = load_model(DEFAULT_MODEL_PATH)


def load_image_file(file_path):
    if not file_path:
        return None
    try:
        img = PILImage.open(file_path)
        img.seek(0)  # 多页 TIFF 取第一页
        img = img.convert("RGB")
        return np.array(img)
    except Exception:
        # PIL 解码失败时，回退到 OpenCV（对部分 TIFF 压缩格式兼容性更好）
        img_bgr = cv2.imread(file_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise gr.Error("无法读取该图像文件，请确认文件未损坏且格式受支持")
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def run_detection(image, conf_threshold):
    if predictor_state["model"] is None:
        raise gr.Error("模型未加载成功，请确认 best.onnx 已放在脚本目录下并重启程序")
    if image is None:
        raise gr.Error("请先为该区域上传或粘贴显微照片")
    try:
        detections, annotated = predictor_state["model"].predict(image, conf_threshold)
    except Exception:
        traceback.print_exc()
        raise gr.Error("推理失败，请检查图像格式是否正确")

    alive = sum(1 for d in detections if d["class_id"] == ALIVE_CLASS_ID)
    dead = sum(1 for d in detections if d["class_id"] == DEAD_CLASS_ID)
    total = alive + dead
    return annotated, alive, dead, total


def recompute_total(alive, dead):
    return (alive or 0) + (dead or 0)



_SUPERSCRIPT_TABLE = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _superscript(n):
    return str(n).translate(_SUPERSCRIPT_TABLE)


def to_sci_notation(value, digits=3):
    if value == 0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    mantissa = value / (10 ** exponent)
    if round(mantissa, digits) >= 10:  # 处理四舍五入导致的进位
        mantissa /= 10
        exponent += 1
    sign = "-" if value < 0 else ""
    return f"{sign}{abs(mantissa):.{digits}f} × 10{_superscript(exponent)}"



def calculate_concentration(a1, d1, t1, a2, d2, t2, a3, d3, t3, a4, d4, t4, dilution_factor):
    alive_vals = [v or 0 for v in (a1, a2, a3, a4)]
    dead_vals = [v or 0 for v in (d1, d2, d3, d4)]
    total_vals = [v or 0 for v in (t1, t2, t3, t4)]

    avg_alive = sum(alive_vals) / 4
    avg_dead = sum(dead_vals) / 4
    avg_total = sum(total_vals) / 4

    dilution = dilution_factor if dilution_factor and dilution_factor > 0 else 1

    conc_alive = avg_alive * 1e4 * dilution
    conc_dead = avg_dead * 1e4 * dilution
    conc_total = avg_total * 1e4 * dilution

    viability = (avg_alive / avg_total * 100) if avg_total > 0 else 0.0

    md = f"""
**细胞存活率：{viability:.1f}%**
<div style="display:flex; gap:12px; flex-wrap:wrap; margin-top:10px;">
<div style="flex:1; min-width:140px; background:#eafbf0; border:1px solid #b6e8c8; border-radius:12px; padding:12px;">
<div style="color:#2e7d4f; font-size:12px;">活细胞浓度</div>
<div style="font-size:19px; font-weight:700; color:#1d6b3c;">{to_sci_notation(conc_alive)}</div>
<div style="color:#5b8c6d; font-size:11px;">个/mL</div>
</div>
<div style="flex:1; min-width:140px; background:#fdecec; border:1px solid #f3bcbc; border-radius:12px; padding:12px;">
<div style="color:#b3261e; font-size:12px;">死细胞浓度</div>
<div style="font-size:19px; font-weight:700; color:#9c1f18;">{to_sci_notation(conc_dead)}</div>
<div style="color:#a36b66; font-size:11px;">个/mL</div>
</div>
<div style="flex:1; min-width:140px; background:#eaf1fd; border:1px solid #bcd3f3; border-radius:12px; padding:12px;">
<div style="color:#1a4fb3; font-size:12px;">细胞总浓度</div>
<div style="font-size:19px; font-weight:700; color:#163f8f;">{to_sci_notation(conc_total)}</div>
<div style="color:#5d77a8; font-size:11px;">个/mL</div>
</div>
"""
    return md, conc_alive



def calculate_plating(n_wells, well_volume_ul, target_cells_per_well, conc_alive):
    if not conc_alive or conc_alive <= 0:
        return "⚠️ 请先在左侧完成「计算细胞浓度」，获得活细胞浓度后再计算铺板方案"
    if not n_wells or not well_volume_ul or not target_cells_per_well:
        return "请完整填写孔数、每孔体积、每孔目标细胞数"

    n_wells = int(n_wells)
    well_volume_ul = float(well_volume_ul)
    target_cells_per_well = float(target_cells_per_well)

    suspension_per_well_ul = target_cells_per_well / conc_alive * 1000

    if suspension_per_well_ul > well_volume_ul:
        return (f"⚠️ 按当前活细胞浓度 **{to_sci_notation(conc_alive)} 个/mL**，"
                f"每孔需取细胞悬液 **{suspension_per_well_ul:.2f} μL**，"
                f"已超过每孔总体积 {well_volume_ul:.0f} μL。\n\n"
                f"请减小稀释倍数（提高细胞浓度）、降低每孔目标细胞数，或增大每孔体积后重新计算。")

    medium_per_well_ul = well_volume_ul - suspension_per_well_ul
    total_suspension_ul = suspension_per_well_ul * n_wells
    total_medium_ul = medium_per_well_ul * n_wells

    md = f"""
<div style="display:flex; gap:12px; flex-wrap:wrap; margin-top:10px;">
<div style="flex:1; min-width:140px; background:#fef2e6; border:1px solid #ffb85e; border-radius:12px; padding:12px;">
<div style="color:#b86b2e; font-size:12px;">细胞悬液总量</div>
<div style="font-size:19px; font-weight:700; color:#9a5a24;">{total_suspension_ul:.1f}</div>
<div style="color:#b8876a; font-size:11px;">μL</div>
</div>
<div style="flex:1; min-width:140px; background:#f2ecfa; border:1px solid #d5c4eb; border-radius:12px; padding:12px;">
<div style="color:#6b4f9a; font-size:12px;">培养基总量</div>
<div style="font-size:19px; font-weight:700; color:#553d7a;">{total_medium_ul:.1f}</div>
<div style="color:#8a78a8; font-size:11px;">μL</div>
</div>
"""
    return md


CUSTOM_CSS = """
.gradio-container {max-width: 1440px !important; margin: auto !important;}
#app-title {text-align:center; margin-bottom:0 !important;}
#app-subtitle {text-align:center; color:#6b7280; margin-top:2px !important; margin-bottom:6px !important;}
#model-status {text-align:center; font-size:13px !important; margin-bottom:14px !important;}
.stat-box input {text-align:center !important; font-weight:600 !important; font-size:16px !important;}
.calc-card {
    border-radius: 16px !important;
    padding: 16px !important;
    background: linear-gradient(135deg, #f3f7ff 0%, #f1fbf5 100%) !important;
    border: 1px solid #dbe6f5 !important;
}
.plate-card {
    border-radius: 16px !important;
    padding: 16px !important;
    background: linear-gradient(135deg, #fff8f0 0%, #fdf2f2 100%) !important;
    border: 1px solid #f0ddc7 !important;
}
.detect-btn {font-weight:600 !important;}
.hint-text {font-size:12px; color:#9aa3af; margin-top:4px;}
"""


def build_region_tab(idx, default_threshold=0.3):
    with gr.TabItem(f"区域 {idx}"):
        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(
                    label="显微照片",
                    type="numpy",
                    sources=["upload", "clipboard"],
                    height=300,
                )

                threshold = gr.Slider(
                    minimum=0.05, maximum=0.95, step=0.05, value=default_threshold,
                    label="置信度阈值",
                )
                detect_btn = gr.Button(f"▶ 开始检测（区域 {idx}）", variant="primary",
                                        elem_classes=["detect-btn"])
            with gr.Column(scale=1):
                img_out = gr.Image(label="检测结果",
                                    height=300, interactive=False)
                with gr.Row():
                    alive_num = gr.Number(label="活细胞数", value=0, precision=0,
                                           elem_classes=["stat-box"])
                    dead_num = gr.Number(label="死细胞数", value=0, precision=0,
                                          elem_classes=["stat-box"])
                    total_num = gr.Number(label="细胞总数", value=0, precision=0,
                                           elem_classes=["stat-box"])

        # file_in.upload(fn=load_image_file, inputs=file_in, outputs=img_in)
        detect_btn.click(
            fn=run_detection,
            inputs=[img_in, threshold],
            outputs=[img_out, alive_num, dead_num, total_num],
        )
        alive_num.change(fn=recompute_total, inputs=[alive_num, dead_num], outputs=total_num)
        dead_num.change(fn=recompute_total, inputs=[alive_num, dead_num], outputs=total_num)

    return alive_num, dead_num, total_num


with gr.Blocks(
    css=CUSTOM_CSS,
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="emerald"),
    title="Lazy Cytometer",
) as app:

    gr.Markdown("# 🔬 Lazy Cytometer", elem_id="app-title")
    gr.Markdown(
        'Shut up and show me the cell counting results!<br>By <a href="https://github.com/XJTU-WXY" target="_blank" rel="noopener noreferrer">XJTU-WXY</a> @ FISSION Lab',
        elem_id="app-subtitle",
    )

    with gr.Row():
        with gr.Column(scale=6):
            with gr.Tabs():
                a1, d1, t1 = build_region_tab(1)
                a2, d2, t2 = build_region_tab(2)
                a3, d3, t3 = build_region_tab(3)
                a4, d4, t4 = build_region_tab(4)

        with gr.Column(scale=4):
            with gr.Row():
                with gr.Column(elem_classes=["calc-card"]):
                    gr.Markdown("### 🧪 细胞浓度")
                    with gr.Row():
                        dilution_in = gr.Number(label="稀释倍数", value=1, minimum=1)
                    calc_btn = gr.Button("▶ 计算细胞浓度", variant="primary")
                    result_md = gr.Markdown("")
                    conc_alive_state = gr.State(0.0)

                with gr.Column(elem_classes=["plate-card"]):
                    gr.Markdown("### 🧫 铺板计划")
                    with gr.Row():
                        n_wells_in = gr.Number(label="铺板孔数", value=6, precision=0)
                        well_volume_in = gr.Number(label="每孔总体积 (μL)", value=200)
                        target_cells_in = gr.Number(label="每孔目标细胞数", value=50000)
                    plate_btn = gr.Button("▶ 计算铺板计划", variant="primary")
                    plate_result_md = gr.Markdown("请先完成细胞浓度计算")

    calc_btn.click(
        fn=calculate_concentration,
        inputs=[a1, d1, t1, a2, d2, t2, a3, d3, t3, a4, d4, t4, dilution_in],
        outputs=[result_md, conc_alive_state],
    )
    plate_btn.click(
        fn=calculate_plating,
        inputs=[n_wells_in, well_volume_in, target_cells_in, conc_alive_state],
        outputs=plate_result_md,
    )


if __name__ == "__main__":
    app.queue().launch(inbrowser=True)