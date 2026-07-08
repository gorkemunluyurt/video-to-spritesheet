


import gradio as gr
import cv2
import math
import numpy as np
from PIL import Image, ImageDraw
from rembg import remove

# --- ÇEKİRDEK İŞLEM FONKSİYONLARI ---

def clean_alpha_channel(pil_image, threshold=135):
    if pil_image.mode != 'RGBA': return pil_image
    r, g, b, a = pil_image.split()
    a = a.point(lambda p: 255 if p > threshold else 0)
    return Image.merge('RGBA', (r, g, b, a))

def apply_green_screen(frame_rgb):
    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    # Standart yeşil ekran aralığı
    mask = cv2.bitwise_not(cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255])))
    rgba = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2RGBA)
    rgba[:, :, 3] = mask
    return Image.fromarray(rgba)

def get_preview(video_path, cr, cb, cl, ct):
    if video_path is None: return None
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret: return None
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    w, h = img.size
    l, t, r, b = int(w*(cl/100)), int(h*(ct/100)), int(w*(1-cr/100)), int(h*(1-cb/100))
    draw.rectangle([l, t, r, b], outline="red", width=5)
    return img

def create_preview_gif(frames, fps=12):
    if not frames: return None
    preview_path = "animation_preview.gif"
    frames[0].save(
        preview_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000/fps),
        loop=0,
        disposal=2
    )
    return preview_path

def create_spritesheet(frames, output_path, sprite_size):
    if not frames: return False
    cols = math.ceil(math.sqrt(len(frames)))
    rows = math.ceil(len(frames) / cols)
    sheet = Image.new('RGBA', (cols * sprite_size, rows * sprite_size), (0, 0, 0, 0))
    for i, f in enumerate(frames):
        f.thumbnail((sprite_size, sprite_size), Image.Resampling.LANCZOS)
        x_offset = (sprite_size - f.width) // 2
        y_offset = (sprite_size - f.height) // 2
        sheet.paste(f, ((i % cols) * sprite_size + x_offset, (i // cols) * sprite_size + y_offset))
    sheet.save(output_path, "PNG")
    return True

# --- HANDLERS ---

def video_ui_handler(video, count, size, method, cr, cb, cl, ct, alpha_t, start_s, end_s, anim_fps):
    if not video: return None, None, "❌ Video seçilmedi."

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w, orig_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = int(start_s * fps)
    end_frame = int(end_s * fps) if end_s > 0 else total_video_frames
    actual_range = end_frame - start_frame
    interval = max(1, actual_range // int(count))

    l_px, t_px = int(orig_w*(cl/100)), int(orig_h*(ct/100))
    r_px, b_px = int(orig_w*(1-cr/100)), int(orig_h*(1-cb/100))

    frames_list = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    for i in range(actual_range):
        ret, frame = cap.read()
        if not ret: break
        if i % interval == 0 and len(frames_list) < int(count):
            cropped = frame[t_px:b_px, l_px:r_px]
            rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            # Seçilen Yöntem: AI veya Green Screen
            processed = remove(pil_img) if method == "AI (rembg)" else apply_green_screen(rgb)
            final_f = clean_alpha_channel(processed, alpha_t)
            frames_list.append(final_f)
    cap.release()

    sheet_path = "video_spritesheet.png"
    create_spritesheet(frames_list, sheet_path, int(size))
    gif_path = create_preview_gif(frames_list, fps=anim_fps)

    return sheet_path, gif_path, f"✅ {len(frames_list)} kare başarıyla işlendi."

def image_ui_handler(image_list, size, bg_remove, alpha_t, anim_fps):
    if not image_list: return None, None, "❌ Görsel seçilmedi."

    processed_images = []
    for img_path in image_list:
        img = Image.open(img_path).convert("RGBA")
        if bg_remove:
            img = remove(img)
            img = clean_alpha_channel(img, alpha_t)
        processed_images.append(img)

    sheet_path = "images_spritesheet.png"
    create_spritesheet(processed_images, sheet_path, int(size))
    gif_path = create_preview_gif(processed_images, fps=anim_fps)

    return sheet_path, gif_path, f"✅ {len(processed_images)} görsel birleştirildi."

# --- ARAYÜZ ---
with gr.Blocks(theme=gr.themes.Soft()) as app:
    gr.Markdown("# 🎮 Spritesheet Maker Pro + Animator")

    with gr.Tabs():
        # SEKME 1: VİDEODAN KARE AL
        with gr.TabItem("🎥 Videodan Kare Al"):
            with gr.Row():
                with gr.Column():
                    v_in = gr.Video(label="Video Yükle")

                    with gr.Group():
                        gr.Markdown("### ✂️ Kırpma & Zaman Ayarları")
                        with gr.Row():
                            start_s = gr.Number(value=0, label="Başlangıç (sn)")
                            end_s = gr.Number(value=0, label="Bitiş (0=Son)")
                        with gr.Row():
                            ct = gr.Slider(0, 80, 0, label="Üst Kırp")
                            cb = gr.Slider(0, 80, 10, label="Alt Kırp")
                        with gr.Row():
                            cl = gr.Slider(0, 80, 0, label="Sol Kırp")
                            cr = gr.Slider(0, 80, 15, label="Sağ Kırp")
                        pre_btn = gr.Button("👁️ Kesim Alanını Önizle")

                    with gr.Group():
                        gr.Markdown("### 🛠️ İşleme Ayarları")
                        m_in = gr.Radio(["AI (rembg)", "Green Screen"], value="AI (rembg)", label="Arkaplan Temizleme Yöntemi")
                        alpha_v = gr.Slider(50, 240, 135, step=5, label="Alpha Temizleme Eşiği")
                        c_in = gr.Slider(2, 64, 12, step=1, label="Kare Sayısı")
                        s_in = gr.Dropdown([128, 256, 512], value=256, label="Sprite Boyutu (px)")
                        fps_v = gr.Slider(1, 60, 12, step=1, label="Oynatma Hızı (FPS)")

                    btn_v = gr.Button("🚀 Spritesheet & Animasyon Oluştur", variant="primary")

                with gr.Column():
                    v_preview = gr.Image(label="Kırpma Önizleme")
                    v_out = gr.Image(label="Final Spritesheet")
                    v_anim = gr.Image(label="Canlı Animasyon (GIF)")
                    v_status = gr.Textbox(label="Durum")

        # SEKME 2: GÖRSELLERİ BİRLEŞTİR
        with gr.TabItem("🖼️ Görselleri Birleştir"):
            with gr.Row():
                with gr.Column():
                    i_in = gr.File(file_count="multiple", label="Görselleri Seç", file_types=["image"])
                    bg_rm = gr.Checkbox(label="Arkaplanları AI ile Sil", value=False)
                    alpha_i = gr.Slider(50, 240, 135, label="Alpha Eşiği")
                    s_in_i = gr.Dropdown([64, 128, 256, 512], value=256, label="Sprite Boyutu")
                    fps_i = gr.Slider(1, 60, 12, step=1, label="Oynatma Hızı (FPS)")
                    btn_i = gr.Button("🎨 Birleştir & Animasyon Oluştur", variant="primary")

                with gr.Column():
                    i_out = gr.Image(label="Final Spritesheet")
                    i_anim = gr.Image(label="Canlı Animasyon (GIF)")
                    i_status = gr.Textbox(label="Durum")

    pre_btn.click(get_preview, [v_in, cr, cb, cl, ct], v_preview)
    btn_v.click(video_ui_handler,
                [v_in, c_in, s_in, m_in, cr, cb, cl, ct, alpha_v, start_s, end_s, fps_v],
                [v_out, v_anim, v_status])

    btn_i.click(image_ui_handler,
                [i_in, s_in_i, bg_rm, alpha_i, fps_i],
                [i_out, i_anim, i_status])

app.launch()