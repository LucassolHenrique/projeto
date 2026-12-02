# ♿ Detecção de Problemas em Calçadas — Acessibilidade Urbana

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interface_Web-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![YOLO](https://img.shields.io/badge/Ultralytics-YOLO-00FFFF?logo=yolo&logoColor=black)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Vis%C3%A3o_Computacional-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![ODS 11](https://img.shields.io/badge/ODS_11-Cidades_e_Comunidades_Sustent%C3%A1veis-F99D26)](https://brasil.un.org/pt-br/sdgs/11)

Aplicação de inteligência artificial e georreferenciamento para **identificar, classificar e mapear problemas de acessibilidade urbana** a partir de fotografias de calçadas, apoiando o levantamento de pontos críticos alinhado ao **ODS 11 — Cidades e Comunidades Sustentáveis**.

---

## 🎯 Objetivo do Projeto

Desenvolver uma ferramenta funcional de apoio ao diagnóstico de acessibilidade urbana que combine:

1. **Visão Computacional (YOLO + OpenCV)** para detectar problemas em imagens de calçadas com caixas delimitadoras e graus de confiança.
2. **Mapeamento Geográfico (Folium + SQLite)** para registrar ocorrências com coordenadas (extraídas automaticamente do GPS EXIF ou marcadas manualmente no mapa) e visualizar áreas críticas.
3. **Monitoramento Experimental MACVI** (*human-in-the-loop*) para auditar a confiabilidade das predições, detectar inconsistências e encaminhar casos duvidosos para avaliação humana.

---

## ⚙️ Como Funciona

```text
Fotografia da calçada (Upload ou Câmera)
   │
   ├──► Extração automática de GPS (metadados EXIF) ou seleção manual no mapa
   │
   ├──► Detector (YOLO customizado `models/best.pt` ou modo protótipo YOLO + OpenCV)
   │
   ├──► Camada Experimental MACVI (qualidade visual, confiança, IoU, geometria e TTA)
   │       ├──► Alta confiabilidade ──► Aprovação automática ──► Mapa Folium + SQLite
   │       └──► Incerto / Inconsistente ──► Fila de Revisão Humana ──► Aprovar / Corrigir / Rejeitar
   │
   └──► Painel & Exportação (métricas, gráficos, CSV e GeoJSON compatível com QGIS)
```

---

## 🏷️ Categorias Detectadas

Inicialmente, o projeto padroniza todas as bases e detecções em **3 categorias**:

| ID | Chave | Categoria | Descrição | Cor no Mapa / Caixa |
|---:|---|---|---|---|
| `0` | `pavimento_danificado` | **Pavimento Danificado** | Buracos, rachaduras, piso quebrado e placas ausentes | Vermelho (`#E53935`) |
| `1` | `desnivel` | **Desnível** | Placas levantadas, degraus abruptos e diferenças de altura | Laranja (`#FB8C00`) |
| `2` | `obstaculo` | **Obstáculo** | Objetos, postes, mobiliário ou veículos que bloqueiam a passagem | Roxo (`#8E24AA`) |

---

## 🛡️ Diferencial: Camada Experimental MACVI

A **MACVI** (`src/macvi.py`) atua logo após a inferência do modelo de detecção para evitar que predições frágeis sejam registradas sem validação humana. Ela avalia **5 critérios objetivos**:

1. **Qualidade visual da imagem (OpenCV)**: verifica nitidez (variância do Laplaciano) e iluminação (brilho médio), alertando inclusive para possíveis *falsos negativos* em fotos borradas ou escuras.
2. **Zona de incerteza de confiança**: sinaliza detecções abaixo do limiar de aprovação automática (padrão `65%`).
3. **Conflito inter-classe por sobreposição (`IoU`)**: detecta caixas altamente sobrepostas (`IoU >= 0.50`) classificadas em categorias distintas.
4. **Consistência sob espelhamento horizontal (TTA)**: reexecuta a detecção na imagem espelhada horizontalmente e sinaliza predições que desaparecem ou mudam drasticamente.
5. **Anomalias geométricas**: identifica caixas delimitadoras desproporcionais (`> 72%` da área da imagem) ou excesso de detecções simultâneas.

Quando qualquer alerta é acionado, a ocorrência recebe o status `revisao_humana` e é listada na aba **🔍 Fila MACVI**, onde um avaliador pode **aprovar**, **corrigir categorias** ou **rejeitar como falso positivo**.

---

## 📚 Bases de Dados para Treinamento

| Fonte | Link | Uso no Projeto |
|---|---|---|
| **Project Sidewalk — São Paulo** | [Sobre](https://sidewalk-sao-paulo.cs.washington.edu/about) • [API](https://sidewalk-sao-paulo.cs.washington.edu/api) | Referência de taxonomia e dados georreferenciados (CSV / GeoJSON) de acessibilidade urbana |
| **Sidewalk Damage (Roboflow)** | [Universe Dataset](https://universe.roboflow.com/daos/sidewalk-damage) | Base com *bounding boxes* (buracos, rachaduras, placas ausentes/levantadas) ideal para o primeiro treinamento YOLO |
| **Accessibility Barriers (Zenodo)** | [Record 6382090](https://zenodo.org/records/6382090) | Imagens de barreiras de acessibilidade (escadas, degraus e rampas) para expansão futura das categorias |

---

## 🧰 Tecnologias Utilizadas

- **Python**: linguagem principal da aplicação e dos scripts de treinamento.
- **Ultralytics YOLO**: detecção de objetos e localização por caixas delimitadoras.
- **OpenCV**: processamento de imagens, análise de nitidez/iluminação, heurísticas de superfície e renderização das anotações.
- **Streamlit**: interface web interativa com upload de fotos, captura por câmera, mapa, fila MACVI e painel analítico.
- **SQLite**: banco relacional local para armazenar ocorrências, detecções, alertas MACVI e decisões de revisão.
- **Folium & streamlit-folium**: mapa interativo (`OpenStreetMap`), marcadores por categoria, agrupamento (*MarkerCluster*) e mapa de calor (*HeatMap*).
- **Pillow, Pandas, PyYAML & Pytest**: leitura de GPS EXIF, tabulação/exportação CSV e GeoJSON, configuração de treino e testes automatizados.

---

## 📁 Estrutura do Projeto

```text
projeto/
├── app.py                      # Aplicação principal Streamlit (4 abas + barra lateral)
├── requirements.txt            # Dependências Python
├── pytest.ini                  # Configuração do Pytest
├── README.md                   # Documentação do projeto
├── src/
│   ├── __init__.py
│   ├── config.py               # Categorias, caminhos, status e parâmetros da MACVI
│   ├── database.py             # Persistência SQLite (ocorrências, detecções, revisão humana e seed demo)
│   ├── detector.py             # Detector YOLO (customizado/protótipo) + heurísticas OpenCV + anotação
│   ├── geo_utils.py            # Extração de GPS EXIF e exportação GeoJSON
│   ├── macvi.py                # Camada experimental MACVI (qualidade, conflito IoU, TTA e trust_score)
│   └── map_builder.py          # Construção de mapas Folium e seletor de coordenadas
├── training/
│   ├── dataset.yaml            # Configuração de classes padrão para o YOLO
│   ├── prepare_dataset.py      # Script para padronizar/remapear datasets Roboflow/YOLO nas 3 classes
│   └── train_yolo.py           # Treino e validação do YOLO com exportação automática para models/best.pt
├── tests/
│   ├── test_database.py        # Testes do banco SQLite e fila de revisão
│   ├── test_detector_and_geo.py# Testes do detector OpenCV, GeoJSON e mapa Folium
│   └── test_macvi.py           # Testes das regras e pontuação da camada MACVI
├── models/                     # Local onde `models/best.pt` é salvo após o treinamento
└── data/
    └── uploads/                # Imagens originais e anotadas salvas localmente
```

---

## 🚀 Instalação e Execução

No PowerShell (Windows):

```powershell
# 1. Criar e ativar o ambiente virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar as dependências
pip install -r requirements.txt

# 3. Iniciar a aplicação Streamlit
.\.venv\Scripts\streamlit.exe run app.py
```

> **Modo Protótipo Imediato:** mesmo antes de treinar um modelo próprio em `models/best.pt`, o aplicativo funciona imediatamente combinando YOLO pré-treinado (obstáculos) + análise OpenCV (danos e desníveis), além de contar com um botão na aba **📊 Painel & Dados** para carregar 4 ocorrências demonstrativas em São Paulo.

---

## 🏋️ Treinamento do Modelo YOLO

1. Baixe a base **Sidewalk Damage** (Roboflow) no formato **YOLOv8 / YOLO11**.
2. Padronize as categorias para `pavimento_danificado` (0), `desnivel` (1) e `obstaculo` (2):

```powershell
.\.venv\Scripts\python.exe training/prepare_dataset.py --source caminho/do/dataset_roboflow --output data/dataset
```

3. Execute o treinamento (o melhor peso será copiado automaticamente para `models/best.pt`):

```powershell
.\.venv\Scripts\python.exe training/train_yolo.py --data data/dataset/dataset.yaml --epochs 50 --model yolo11n.pt
```

Assim que `models/best.pt` estiver presente, o aplicativo passará a usá-lo automaticamente.

---

## 🧪 Testes Automatizados

```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## 🗺️ Plano de Desenvolvimento

- [x] Definir arquitetura, stack e padronização das 3 categorias iniciais
- [x] Implementar pipeline de preparação/remapeamento de datasets e script de treino YOLO
- [x] Desenvolver aplicativo Streamlit para envio de fotografias e visualização de detecções
- [x] Integrar mapa interativo (Folium) e persistência local (SQLite + exportação CSV/GeoJSON)
- [x] Integrar a camada experimental **MACVI** com fila de revisão humana
- [ ] Baixar e consolidar os datasets externos (Roboflow, Project Sidewalk e Zenodo)
- [ ] Treinar e avaliar métricas (`mAP@50`, Precisão, Recall) do modelo `models/best.pt` em campo
