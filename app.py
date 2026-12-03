"""Domates hastalık asistanı — Gradio demo arayüzü (tamamen yerel çalışır).

Kullanım:
    python app.py            # Gemma 3 4B (en iyi kalite)   http://127.0.0.1:7860
    python app.py --fast     # Gemma 3 1B + damıtılmış LoRA (~3 kat hızlı)
    python app.py --telefon  # aynı Wi-Fi'deki telefondan aç; Safari > Ana Ekrana Ekle
"""
import argparse
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from assistant import DEFAULT_LLM, Assistant  # noqa: E402

ROOT = Path(__file__).resolve().parent
FAST = {"llm": "mlx-community/gemma-3-1b-it-4bit", "adapter": ROOT / "models" / "lora_gemma1b"}
_args = argparse.Namespace(fast=False)
_assistant = None


def get_assistant():
    global _assistant
    if _assistant is None:
        _assistant = Assistant(**FAST) if _args.fast else Assistant(llm=DEFAULT_LLM)
    return _assistant


def sources_md(sources):
    if not sources:
        return ""
    lines = ["**Kaynaklar** (T.C. Tarım ve Orman Bakanlığı, TAGEM teknik talimatları)"]
    for i, c in enumerate(sources, 1):
        p = c["pages"]
        page = f"s. {p[0]}" if p[0] == p[1] else f"s. {p[0]}–{p[1]}"
        snippet = c["text"][:350].replace("\n", " ")
        lines.append(f"<details><summary>[{i}] {c['doc_title']}, {page} — {c['section'][:80]}</summary>\n\n{snippet}…\n</details>")
    return "\n\n".join(lines)


def run(image, note, question):
    if image is None and not (question or "").strip():
        return {}, None, "Bir yaprak fotoğrafı yükle veya bir soru yaz.", ""
    a = get_assistant()
    r = a.answer(image=image, note=note or "", question=question or "")
    label, heat = {}, None
    d = r["diagnosis"]
    if d:
        if d.get("ood"):
            label = {"Domates yaprağı olarak tanınmadı": 1.0}
        else:
            label = {p["name_tr"]: p["prob"] for p in d["top"]}
            heat = a.classifier.explain(image)
    table = f"\n\n### İlaçlı mücadele (resmi teknik talimat ekinden)\n\n{r['pesticide_table']}" if r["pesticide_table"] else ""
    footer = f"\n\n<sub>{r['seconds']} sn · {r['llm']}</sub>"
    return label, heat, r["answer"] + table + footer, sources_md(r["sources"])


with gr.Blocks(title="Domates Hastalık Asistanı") as demo:
    gr.Markdown("# 🍅 Domates Hastalık Asistanı\nYaprak fotoğrafından hastalık tahmini + resmi teknik talimatlara dayalı öneri. "
                "**Tavsiye niteliğindedir; ilaçlamadan önce il/ilçe tarım müdürlüğüne danış ve ilaç etiketini oku.**")
    with gr.Row():
        with gr.Column(scale=1):
            image = gr.Image(type="pil", label="Yaprak fotoğrafı", height=320)
            note = gr.Textbox(label="Not (isteğe bağlı)", placeholder="örn. serada, son günler çok nemli, alt yapraklarda başladı")
            question = gr.Textbox(label="Soru (isteğe bağlı)", placeholder="örn. hangi ilacı kullanabilirim?")
            btn = gr.Button("Analiz et", variant="primary")
        with gr.Column(scale=2):
            with gr.Row():
                label = gr.Label(label="Fotoğraf analizi (ilk 3 tahmin)", num_top_classes=3)
                heat = gr.Image(label="Modelin baktığı yer (dikkat haritası)", height=240, interactive=False)
            answer = gr.Markdown()
            sources = gr.Markdown()
    ex = ROOT / "docs" / "examples"
    gr.Examples(
        examples=[[str(ex / "tarla_late_blight.jpg"), "açık alanda, son günler yağmurlu", "Ne yapmalıyım?"],
                  [str(ex / "lab_bacterial_spot.jpg"), "serada", "Bakırlı ilaç işe yarar mı?"],
                  [str(ex / "lab_yellow_leaf_curl_virus.jpg"), "", "Virüsün ilacı var mı?"],
                  [str(ex / "baska_bitki_apple.jpg"), "", ""],
                  [None, "", "Domates güvesi için feromon tuzakları nasıl kullanılır?"]],
        inputs=[image, note, question], label="Örnekler (tıkla, sonra Analiz et)")
    btn.click(run, [image, note, question], [label, heat, answer, sources])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="Gemma 1B + LoRA (damıtılmış) ile hızlı mod")
    ap.add_argument("--telefon", action="store_true",
                    help="Aynı ağdaki telefondan (veya Tailscale ile dışarıdan) erişime aç")
    ap.add_argument("--port", type=int, default=7860)
    _args = ap.parse_args()
    if _args.telefon:
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))  # paket gönderilmez; yalnızca yerel IP'yi öğrenmek için
            ip = s.getsockname()[0]
        except OSError:
            ip = "<Mac'in IP adresi>"
        finally:
            s.close()
        print(f"\n📱 Telefondan aç (aynı Wi-Fi): http://{ip}:{_args.port}\n"
              f"   Safari > Paylaş > Ana Ekrana Ekle ile uygulama gibi kullan.\n")
    demo.launch(server_name="0.0.0.0" if _args.telefon else "127.0.0.1", server_port=_args.port,
                pwa=True, favicon_path=str(ROOT / "docs" / "icon.png"))
