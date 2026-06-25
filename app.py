"""
OPTIVISION — Streamlit web app.
Detects and classifies parafusos, porcas, arruelas using SVM + OpenCV pipeline.
"""
import time
import os
import sys
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import classifier
import processing
from generate_data import generate_dataset

st.set_page_config(page_title="OPTIVISION", page_icon="👁️", layout="wide")

# ── sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("OPTIVISION")
st.sidebar.caption("Inspeção Óptica Inteligente")
st.sidebar.divider()
st.sidebar.subheader("⚙️ Configurações")

st.sidebar.subheader("🔬 Pré-processamento")
bilateral_sigma = st.sidebar.slider("Sigma bilateral", 10, 200, 90, 10)
blur_k = st.sidebar.slider("Kernel blur", 1, 15, 5, 2)
thresh_val = st.sidebar.slider("Limiar (threshold)", 50, 254, 190, 5)
dilate_k = st.sidebar.slider("Kernel dilatação", 1, 10, 4)
dilate_iter = st.sidebar.slider("Iterações dilatação", 1, 5, 1)
min_area = st.sidebar.slider("Área mínima objeto (px)", 50, 2000, 200, 50)

st.sidebar.subheader("🤖 SVM")
svm_C = st.sidebar.select_slider("C (penalização)", [0.1, 1.0, 10.0, 100.0], value=10.0)
svm_kernel = st.sidebar.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"], index=0)

# ── main ─────────────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='font-size:2.8rem; font-weight:900; letter-spacing:0.08em; margin-bottom:0'>
  👁️ OPTIVISION
</h1>
<p style='font-size:1.1rem; color:#888; margin-top:0.2rem'>
  Sistema de Inspeção Óptica Automatizada · Visão Computacional + SVM
</p>
""", unsafe_allow_html=True)
st.caption("Pipeline: Bilateral → Blur → Threshold → Dilatação → Componentes Conectados → SVM")

tab_inspect, tab_train, tab_about = st.tabs(["🔍 Inspecionar", "🤖 Treinar SVM", "ℹ️ Sobre"])

# ── TAB: TREINAR ─────────────────────────────────────────────────────────────
with tab_train:
    st.header("Treinamento do Classificador SVM")

    col1, col2 = st.columns(2)
    with col1:
        n_per_class = st.number_input("Exemplos por classe", 50, 1000, 200, 50)
    with col2:
        test_pct = st.slider("% para teste", 10, 40, 20, 5)

    if st.button("🚀 Gerar dados e treinar", type="primary"):
        with st.spinner("Gerando dados sintéticos..."):
            t0 = time.perf_counter()
            X, y = generate_dataset(n_per_class=n_per_class)
            gen_time = time.perf_counter() - t0

        st.info(f"✅ {len(X)} exemplos gerados em {gen_time:.2f}s  "
                f"({n_per_class} parafusos · {n_per_class} porcas · {n_per_class} arruelas)")

        with st.spinner("Treinando SVM..."):
            metrics = classifier.train(
                X, y,
                test_size=test_pct / 100,
                C=svm_C,
                kernel=svm_kernel,
            )

        st.success("Modelo treinado e salvo!")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Acurácia", f"{metrics['accuracy']:.1%}")
        c2.metric("Erro", f"{metrics['error_pct']:.2f}%")
        c3.metric("Tempo treino", f"{metrics['train_time']*1000:.1f} ms")
        c4.metric("Vetores de suporte", metrics["support_vectors"])

        st.subheader("Relatório de Classificação")
        report_df = pd.DataFrame(metrics["report"]).T.drop(
            ["accuracy", "macro avg", "weighted avg"], errors="ignore"
        )
        st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)

        st.subheader("Matriz de Confusão")
        fig, ax = plt.subplots(figsize=(5, 4))
        cm = metrics["confusion_matrix"]
        labels = classifier.CLASSES
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        ax.set_xlabel("Predito"); ax.set_ylabel("Real")
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.info(f"Treino: {metrics['n_train']} | Teste: {metrics['n_test']} | "
                f"Kernel: {svm_kernel} | C={svm_C}")

        # Show example synthetic images
        st.subheader("Exemplos de Dados Sintéticos")
        from generate_data import make_parafuso, make_porca, make_arruela
        fig2, axes = plt.subplots(1, 3, figsize=(9, 3))
        for ax, fn, name in zip(axes,
                                 [make_parafuso, make_porca, make_arruela],
                                 ["Parafuso", "Porca", "Arruela"]):
            img = fn()
            ax.imshow(img, cmap="gray")
            ax.set_title(name)
            ax.axis("off")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

# ── TAB: INSPECIONAR ─────────────────────────────────────────────────────────
with tab_inspect:
    svm_model, svm_scaler = classifier.load_model()
    if svm_model is None:
        st.warning("⚠️ Modelo SVM não encontrado. Treine primeiro na aba **Treinar SVM**.")

    uploaded = st.file_uploader(
        "Carregar imagem para inspeção",
        type=["jpg", "jpeg", "png", "bmp", "pgm"],
    )

    # Demo images from course
    demo_dir = os.path.join(os.path.dirname(__file__), "demo_images")
    if os.path.isdir(demo_dir):
        demo_files = [f for f in os.listdir(demo_dir)
                      if f.lower().endswith((".jpg", ".png", ".bmp", ".pgm"))]
        if demo_files:
            st.markdown("**Ou usar imagem de demonstração:**")
            demo_cols = st.columns(min(len(demo_files), 4))
            chosen_demo = None
            for i, fname in enumerate(demo_files):
                if demo_cols[i % 4].button(fname, key=f"demo_{i}"):
                    chosen_demo = os.path.join(demo_dir, fname)

    img_bgr = None
    img_name = "imagem"

    if uploaded:
        file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_name = uploaded.name
    elif "chosen_demo" in dir() and chosen_demo:
        img_bgr = cv2.imread(chosen_demo)
        img_name = os.path.basename(chosen_demo)

    if img_bgr is not None:
        t_start = time.perf_counter()

        # ── preprocessing ────────────────────────────────────────────────────
        pipe = processing.preprocess(
            img_bgr,
            bilateral_d=1,
            bilateral_sigma=bilateral_sigma,
            blur_k=blur_k,
            thresh_val=thresh_val,
            dilate_k=dilate_k,
            dilate_iter=dilate_iter,
        )

        # ── segmentation ─────────────────────────────────────────────────────
        t_seg = time.perf_counter()
        labels_map, df_objects = processing.segment(pipe["dilated"], min_area=min_area)
        seg_time = (time.perf_counter() - t_seg) * 1000

        # ── classification ────────────────────────────────────────────────────
        t_cls = time.perf_counter()
        predictions = []
        if svm_model and len(df_objects) > 0:
            feats = list(df_objects["features"])
            predictions = classifier.predict(feats, svm=svm_model, scaler=svm_scaler)
        elif len(df_objects) > 0:
            # fallback: rule-based (area + aspect ratio)
            for _, row in df_objects.iterrows():
                area = row["AREA"]
                asp = row["ASPECTO"]
                if asp > 1.3 and area > 1500:
                    predictions.append(("parafuso", 0.0))
                elif area < 1200:
                    predictions.append(("porca", 0.0))
                else:
                    predictions.append(("arruela", 0.0))
        cls_time = (time.perf_counter() - t_cls) * 1000
        total_time = (time.perf_counter() - t_start) * 1000

        # ── result image ──────────────────────────────────────────────────────
        result_img = processing.draw_results(img_bgr, df_objects, predictions)
        label_img = processing.colorize_labels(labels_map, int(labels_map.max()) + 1)

        # ── AOI verdict ───────────────────────────────────────────────────────
        counts = {}
        for label, _ in predictions:
            counts[label] = counts.get(label, 0) + 1

        n_parafusos = counts.get("parafuso", 0)
        n_porcas = counts.get("porca", 0)
        n_arruelas = counts.get("arruela", 0)
        aprovado = n_parafusos >= 10 and n_porcas >= 10

        # ── display ───────────────────────────────────────────────────────────
        st.subheader(f"Resultado: **{img_name}**")

        if aprovado:
            st.success("✅ CONJUNTO APROVADO — 10 parafusos e 10 porcas detectados")
        else:
            msgs = []
            if n_parafusos < 10:
                msgs.append(f"falta(m) **{10 - n_parafusos}** parafuso(s)")
            if n_porcas < 10:
                msgs.append(f"falta(m) **{10 - n_porcas}** porca(s)")
            st.error("❌ CONJUNTO REPROVADO — " + " | ".join(msgs))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🔩 Parafusos", n_parafusos, delta=f"{n_parafusos-10:+d}" if n_parafusos != 10 else None)
        m2.metric("🔧 Porcas", n_porcas, delta=f"{n_porcas-10:+d}" if n_porcas != 10 else None)
        m3.metric("⭕ Arruelas", n_arruelas)
        m4.metric("⏱️ Total", f"{total_time:.1f} ms")

        # ── pipeline visualization ─────────────────────────────────────────
        st.subheader("Pipeline de Processamento")
        stages = [
            ("Original", cv2.cvtColor(pipe["original"], cv2.COLOR_BGR2RGB)),
            ("Canal Verde", pipe["green_channel"]),
            ("Filtro Bilateral", pipe["bilateral"]),
            ("Blur", pipe["blur"]),
            ("Binarizada", pipe["threshold"]),
            ("Dilatação", pipe["dilated"]),
        ]
        cols = st.columns(len(stages))
        for col, (name, img) in zip(cols, stages):
            col.image(img, caption=name, use_container_width=True,
                      channels="RGB" if img.ndim == 3 else "GRAY")

        # ── result images ──────────────────────────────────────────────────
        st.subheader("Segmentação e Classificação")
        rc1, rc2 = st.columns(2)
        rc1.image(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB),
                  caption="Objetos classificados", use_container_width=True)
        rc2.image(cv2.cvtColor(label_img, cv2.COLOR_BGR2RGB),
                  caption="Componentes conectados", use_container_width=True)

        # ── object table ───────────────────────────────────────────────────
        if len(df_objects) > 0:
            st.subheader("Objetos Detectados")
            df_show = df_objects[["X", "Y", "W", "H", "AREA", "ASPECTO"]].copy()
            df_show["AREA"] = df_show["AREA"].astype(int)
            df_show["ASPECTO"] = df_show["ASPECTO"].round(3)
            df_show.insert(0, "Classe", [p[0] for p in predictions])
            df_show.insert(1, "Confiança", [f"{p[1]:.1%}" for p in predictions])
            st.dataframe(df_show, use_container_width=True)

        # ── performance ────────────────────────────────────────────────────
        st.subheader("Desempenho")
        pc1, pc2, pc3 = st.columns(3)
        pc1.metric("Pré-processamento", f"{pipe['preprocess_ms']:.1f} ms")
        pc2.metric("Segmentação", f"{seg_time:.1f} ms")
        pc3.metric("Classificação", f"{cls_time:.1f} ms")

# ── TAB: SOBRE ────────────────────────────────────────────────────────────────
with tab_about:
    st.markdown("""
<h2 style='font-size:2rem; font-weight:800; letter-spacing:0.06em'>👁️ OPTIVISION</h2>
<p style='font-size:1.05rem; color:#aaa'>Sistema de Inspeção Óptica Automatizada</p>
""", unsafe_allow_html=True)

    st.markdown("""
Sistema de visão computacional para detecção e classificação de componentes mecânicos
(parafusos, porcas e arruelas) utilizando processamento de imagem com OpenCV e aprendizado
de máquina com SVM — desenvolvido como projeto acadêmico na **Unoesc**, 2026.

---

### 🔬 Pipeline de Processamento
| Etapa | Técnica | Biblioteca |
|-------|---------|------------|
| Pré-processamento | Filtro bilateral, Blur, Limiarização, Dilatação | OpenCV |
| Segmentação | Componentes Conectados (`connectedComponentsWithStats`) | OpenCV |
| Extração de features | Área, Relação de aspecto, Solidez, Circularidade | OpenCV |
| Classificação | SVM (Support Vector Machine) | scikit-learn |
| Interface | Web app interativa | Streamlit |

### 🔩 Classes Reconhecidas
- **Parafuso** — objeto alongado, alta relação de aspecto (W/H > 1.3)
- **Porca** — hexagonal compacta, área média
- **Arruela** — anel circular, relação de aspecto ≈ 1.0

### ✅ Critério de Aprovação
Conjunto aprovado quando ≥ 10 parafusos **E** ≥ 10 porcas detectados na imagem.

### 📐 Features do SVM
1. **Área** — número de pixels do objeto
2. **Relação de aspecto** — largura / altura da bounding box
3. **Solidez** — área / área do casco convexo
4. **Circularidade** — 4π·área / perímetro²

---

### 👨‍💻 Desenvolvedores

| Nome | |
|------|---|
| **Vinicius Lazarotto** | Unoesc · 2026 |
| **Luiz Henrique Graziottin de Oliveira** | Unoesc · 2026 |

---

### 📚 Referências
- Herculano De Biasi, *Visão Computacional — Estudo de Caso AOI*, Unoesc, 2026
- Herculano De Biasi, *ML — SVM (Support Vector Machines)*, Unoesc, 2025
""")
