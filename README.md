# ♿ Aplicativo de Detecção de Problemas em Calçadas — Acessibilidade Urbana

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interface_Web-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![YOLO](https://img.shields.io/badge/Ultralytics-YOLO-00FFFF?logo=yolo&logoColor=black)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Vis%C3%A3o_Computacional-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Google Gemini](https://img.shields.io/badge/Google_Gemini-Multimodal-4285F4?logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![ODS 11](https://img.shields.io/badge/ODS_11-Cidades_e_Comunidades_Sustent%C3%A1veis-F99D26)](https://brasil.un.org/pt-br/sdgs/11)

Sistema funcional de inteligência artificial e georreferenciamento desenvolvido para **identificar, classificar e mapear problemas de acessibilidade urbana** em fotografias de calçadas, apoiando o diagnóstico de pontos críticos alinhado ao **ODS 11 — Cidades e Comunidades Sustentáveis**.

---

## 👥 Integrantes do Grupo

> *(Preencher os nomes completos dos integrantes antes da entrega final)*

- `[Nome do Integrante 1]`
- `[Nome do Integrante 2]`
- `[Nome do Integrante 3]`
- `[Nome do Integrante 4]`
- `[Nome do Integrante 5]`

---

## 🌍 ODS Escolhida, Problema e Justificativa

### 1. ODS escolhida e metas relacionadas

- **ODS 11 — Cidades e Comunidades Sustentáveis**: *Tornar as cidades e os assentamentos humanos inclusivos, seguros, resilientes e sustentáveis.*
- **Meta 11.7**: *Proporcionar o acesso universal a espaços públicos seguros, inclusivos, acessíveis e verdes, particularmente para as mulheres e crianças, **pessoas idosas e pessoas com deficiência**.*
- **Meta 11.2**: *Proporcionar o acesso a sistemas de transporte seguros, acessíveis, sustentáveis e a preço acessível para todos, melhorando a segurança rodoviária e expandindo os transportes públicos, com especial atenção para as necessidades das pessoas em situação de vulnerabilidade, mulheres, crianças, **pessoas com deficiência e idosos**.*

Referências oficiais: [ONU Brasil — ODS](https://brasil.un.org/pt-br/sdgs) • [Indicadores Brasileiros para os ODS (IBGE)](https://odsbrasil.gov.br/) • [UN Sustainable Development Goals](https://www.un.org/sustainabledevelopment/)

### 2. Qual é o problema, quem é afetado e por que importa?

Em **Porto Alegre**, no **Rio Grande do Sul** e na maior parte das cidades brasileiras, calçadas deterioradas — com buracos, rachaduras, placas levantadas, degraus sem rampa e obstáculos físicos — comprometem a mobilidade cotidiana.

- **Quem é afetado:** pessoas com deficiência (cadeirantes, pessoas com mobilidade reduzida e deficiência visual), idosos, gestantes, pessoas com carrinhos de bebê e pedestres em geral.
- **Por que importa:** barreiras nas calçadas restringem o direito de ir e vir com segurança e autonomia, aumentam o risco de quedas e obrigam pedestres a dividirem a rua com veículos. Além disso, o poder público raramente dispõe de um mapeamento atualizado e padronizado desses pontos críticos.

### 3. Como a solução proposta enfrenta o problema?

A aplicação permite que qualquer usuário envie ou capture uma fotografia de calçada diretamente pelo navegador. O sistema:

1. **Detecta e localiza** automaticamente os problemas na imagem com caixas delimitadoras e grau de confiança.
2. **Associa a localização geográfica** (extraída dos metadados GPS EXIF da foto ou marcada no mapa).
3. **Audita a confiabilidade** da predição pela camada **MACVI**, encaminhando casos duvidosos para revisão humana.
4. **Gera segunda opinião multimodal e protocolo 156** (opcional) usando a **API do Google Gemini** (`gemini-4-hydrogen`), avaliando risco urbano e redigindo texto pronto para encaminhamento à prefeitura.
5. **Registra e exibe os pontos críticos** em um mapa interativo (`Folium`) com filtros por categoria, agrupamento de pinos, mapa de calor (*heatmap*) e exportação em **CSV** e **GeoJSON** para apoio à manutenção urbana.

### 4. Por que a Inteligência Artificial faz sentido aqui?

Sem inteligência artificial, o levantamento dependeria de vistorias presenciais lentas ou da triagem manual de milhares de fotografias enviadas por cidadãos, o que é caro, sujeito a critérios subjetivos e difícil de escalar.

Com visão computacional (**YOLO + OpenCV**), o sistema analisa imagens reais em segundos, identifica múltiplas ocorrências simultâneas e padroniza automaticamente os problemas nas 3 categorias do projeto. Somada à camada **MACVI** e à segunda opinião multimodal do **Google Gemini**, a aplicação combina detecção local rápida, auditoria de incertezas e geração automática de laudo técnico e protocolo 156 para o poder público.

---

## ⚙️ Como o Sistema Funciona

```text
Fotografia da calçada (Upload ou Câmera)
   │
   ├──► Extração automática de GPS (metadados EXIF) ou seleção manual no mapa (Porto Alegre/RS)
   │
   ├──► Detector (YOLO customizado `models/best.pt` ou modo protótipo YOLO + OpenCV)
   │
   ├──► Camada Experimental MACVI (qualidade visual, confiança, IoU, geometria e TTA)
   │       ├──► Alta confiabilidade ──► Aprovação automática ──► Mapa Folium + SQLite
   │       └──► Incerto / Inconsistente ──► Fila de Revisão Humana ──► Aprovar / Corrigir / Rejeitar
   │
   ├──► Segunda Opinião Multimodal (Google Gemini via `google-genai` — opcional)
   │       └──► Laudo técnico estruturado (JSON) + Nível de risco + Texto de Protocolo 156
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

A **MACVI** (`src/macvi.py`) atua logo após a inferência do modelo de detecção para monitorar a confiabilidade dos resultados e evitar registros incorretos no mapa. Ela avalia **5 critérios objetivos**:

1. **Qualidade visual da imagem (OpenCV)**: verifica nitidez (variância do Laplaciano) e iluminação (brilho médio), alertando inclusive para possíveis *falsos negativos* em fotos borradas ou escuras.
2. **Zona de incerteza de confiança**: sinaliza detecções abaixo do limiar de aprovação automática (padrão `65%`).
3. **Conflito inter-classe por sobreposição (`IoU`)**: detecta caixas altamente sobrepostas (`IoU >= 0.50`) classificadas em categorias distintas.
4. **Consistência sob espelhamento horizontal (TTA)**: reexecuta a detecção na imagem espelhada horizontalmente e sinaliza predições que desaparecem ou variam além do limite esperado.
5. **Anomalias geométricas**: identifica caixas delimitadoras desproporcionais (`> 72%` da área da imagem) ou excesso de detecções simultâneas.

Quando qualquer alerta é acionado, a ocorrência recebe o status `revisao_humana` e entra na aba **🔍 Fila MACVI**, onde um avaliador humano pode **aprovar**, **corrigir categorias** ou **rejeitar como falso positivo**.

---

## 📚 Bases de Dados para Treinamento

| Fonte | Link | Uso no Projeto |
|---|---|---|
| **Project Sidewalk — São Paulo** | [Sobre](https://sidewalk-sao-paulo.cs.washington.edu/about) • [API](https://sidewalk-sao-paulo.cs.washington.edu/api) | Referência de taxonomia e dados georreferenciados (CSV / GeoJSON) de acessibilidade urbana |
| **Sidewalk Damage (Roboflow)** | [Universe Dataset](https://universe.roboflow.com/daos/sidewalk-damage) | Base com *bounding boxes* (buracos, rachaduras, placas ausentes/levantadas) ideal para o primeiro treinamento YOLO |
| **Accessibility Barriers (Zenodo)** | [Record 6382090](https://zenodo.org/records/6382090) | Imagens de barreiras de acessibilidade (escadas, degraus e rampas) para expansão futura das categorias |

---

## 🧰 Tecnologias Utilizadas

- **Python**: linguagem principal da aplicação e dos scripts de preparação/treino.
- **Ultralytics YOLO**: detecção de objetos e localização por caixas delimitadoras.
- **OpenCV**: processamento de imagens, análise de nitidez/iluminação, heurísticas de superfície e renderização das anotações.
- **Google Gemini (`google-genai` / `gemini-4-hydrogen`)**: análise multimodal com saída estruturada (Pydantic) para segunda opinião sobre alertas da MACVI, classificação de risco e geração de texto pronto para protocolo 156.
- **Streamlit**: interface web interativa com upload de fotos, captura por câmera, mapa, fila MACVI e painel analítico.
- **SQLite**: banco relacional local para armazenar ocorrências, detecções, alertas MACVI e decisões de revisão.
- **Folium & streamlit-folium**: mapa interativo (`OpenStreetMap`), marcadores por categoria, agrupamento (*MarkerCluster*) e mapa de calor (*HeatMap*).
- **Pillow, Pandas, PyYAML & Pytest**: leitura de GPS EXIF, exportação CSV e GeoJSON, configuração de treino e testes automatizados.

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
│   ├── config.py               # Categorias, coordenadas padrão (Porto Alegre), status e MACVI
│   ├── database.py             # Persistência SQLite (ocorrências, detecções, revisão humana e seed)
│   ├── detector.py             # Detector YOLO (customizado/protótipo) + heurísticas OpenCV + anotação
│   ├── gemini_advisor.py       # Segunda opinião multimodal com Google Gemini (Interactions API + Pydantic)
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
│   ├── test_gemini_advisor.py  # Testes da camada Gemini (mock + migração SQLite)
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

# 3. (Opcional) Configurar a chave do Google Gemini para laudo técnico e protocolo 156
$env:GEMINI_API_KEY = "SUA_CHAVE_DO_GOOGLE_AI_STUDIO"

# 4. Iniciar a aplicação Streamlit
.\.venv\Scripts\streamlit.exe run app.py
```

> **Modo Protótipo e Dados de Demonstração:** mesmo sem `GEMINI_API_KEY` ou sem treinar um modelo próprio em `models/best.pt`, o aplicativo funciona de ponta a ponta localmente combinando YOLO pré-treinado (obstáculos) + análise OpenCV (danos e desníveis) + MACVI. A chave do Gemini também pode ser informada diretamente na barra lateral do Streamlit para gerar a segunda opinião multimodal e o texto de protocolo 156. Na aba **📊 Painel & Dados**, também é possível carregar **4 ocorrências demonstrativas em Porto Alegre (RS)** para testar o mapa e a fila de revisão MACVI imediatamente.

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

Assim que `models/best.pt` estiver presente, o aplicativo passará a utilizá-lo automaticamente.

---

## 🧪 Testes Automatizados

```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## 🗺️ Plano de Desenvolvimento

- [x] Definir arquitetura, stack, ODS 11 (Metas 11.2 e 11.7) e padronização das 3 categorias
- [x] Implementar pipeline de preparação/remapeamento de datasets e script de treino YOLO
- [x] Desenvolver aplicativo Streamlit para envio de fotografias e visualização de detecções
- [x] Integrar mapa interativo (Folium) centrado em Porto Alegre e persistência em SQLite + CSV/GeoJSON
- [x] Integrar a camada experimental **MACVI** com fila de revisão humana
- [x] Integrar segunda opinião multimodal e geração de protocolo 156 com **Google Gemini**
- [ ] Preencher os nomes dos integrantes do grupo e publicar o repositório remoto no GitHub
- [ ] Baixar e consolidar os datasets externos (Roboflow, Project Sidewalk e Zenodo) e treinar `models/best.pt`
