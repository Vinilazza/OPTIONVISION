# 👁️ OPTIVISION

Sistema de Inspeção Óptica Automatizada para classificação de componentes mecânicos (parafusos, porcas, arruelas) usando OpenCV + SVM + Streamlit.

**Desenvolvido por:** Vinicius Lazarotto · Luiz Henrique Graziottin de Oliveira  
**Disciplina:** Visão Computacional — Unoesc Campus Videira · 7ª Fase · 2026  
**Professor:** Herculano de Biasi

---

## Requisitos

- Python 3.10 ou superior
- pip

---

## Como executar

### 1. Clonar ou copiar o projeto

Copie a pasta `aoi_inspector` para o computador.

### 2. (Opcional) Criar ambiente virtual

```bash
python -m venv venv
```

Ativar no Windows:
```bash
venv\Scripts\activate
```

Ativar no Linux/Mac:
```bash
source venv/bin/activate
```

### 3. Instalar dependências

```bash
pip install -r requirements.txt
```

### 4. Executar o app

```bash
python -m streamlit run app.py
```

O browser abre automaticamente em `http://localhost:8501`.  
Se não abrir, acesse manualmente.

---

## Como usar

### Treinar o modelo (primeiro uso)

1. Acesse a aba **Treinar SVM**
2. Defina o número de exemplos por classe (padrão: 200)
3. Clique em **Gerar dados e treinar**
4. Aguarde — modelo salvo automaticamente como `svm_model.pkl`

### Inspecionar uma imagem

1. Acesse a aba **Inspecionar**
2. Faça upload de uma imagem (JPG, PNG, BMP, PGM) **ou** use uma das imagens de demonstração
3. O sistema exibe:
   - Pipeline de processamento (6 etapas)
   - Objetos segmentados e classificados
   - Contagem de parafusos, porcas e arruelas
   - Veredicto: **APROVADO** (≥10 parafusos e ≥10 porcas) ou **REPROVADO**
   - Tempo de execução de cada etapa

### Ajustar parâmetros (sidebar)

| Parâmetro | Descrição |
|-----------|-----------|
| Sigma bilateral | Intensidade do filtro de suavização |
| Kernel blur | Tamanho do blur gaussiano |
| Limiar (threshold) | Valor de binarização |
| Kernel dilatação | Tamanho do elemento morfológico |
| Iterações dilatação | Número de passadas da dilatação |
| Área mínima | Filtro de ruído por tamanho de objeto |
| C (SVM) | Penalização do SVM |
| Kernel SVM | Tipo de kernel (rbf, linear, poly, sigmoid) |

---

## Imagens de demonstração

A pasta `demo_images/` contém imagens prontas para testar:

| Arquivo | Cenário |
|---------|---------|
| `aprovado_10x10.png` | 10 parafusos + 10 porcas — APROVADO |
| `faltam_parafusos_7.png` | Apenas 7 parafusos — REPROVADO |
| `faltam_porcas_5.png` | Apenas 5 porcas — REPROVADO |
| `misturado_8x8.png` | Mix incompleto — REPROVADO |

---

## Estrutura do projeto

```
aoi_inspector/
├── app.py              # Interface Streamlit (ponto de entrada)
├── classifier.py       # Treinamento e inferência SVM
├── processing.py       # Pipeline de visão computacional
├── generate_data.py    # Gerador de dataset sintético
├── requirements.txt    # Dependências Python
├── svm_model.pkl       # Modelo treinado (gerado após treinar)
└── demo_images/        # Imagens de exemplo
```

---

## Dependências

| Biblioteca | Uso |
|------------|-----|
| OpenCV | Processamento de imagem e segmentação |
| scikit-learn | Classificador SVM |
| Streamlit | Interface web |
| NumPy | Operações numéricas |
| Pandas | Tabela de objetos detectados |
| Matplotlib | Matriz de confusão |
| Pillow | Leitura de imagens |
