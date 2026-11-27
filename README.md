# SWA Model With Adapter Logic Semantic

Runtime de inferência semântica, adaptação neural (AutoLoRA / XPU) e persistência de tensores da **Meta-Realidade (`.aeon-reality/`)** do ecossistema **Aeon / SWA**.

## Arquitetura
```
  Gateway Rust (:8050) / Orquestradores
          │
          ▼
  model-with-adpter-logic-semantic (AutoLoRA + XPU/CPU)
          ├──▶ .aeon-reality/tensors/*.f32 (640D)
          └──▶ PostgreSQL swa_matrix (DECISION_TRACE_DSN)
```

## Principais Arquivos
| Arquivo / Pasta | Responsabilidade |
| :--- | :--- |
| `requirements.txt` | Stack PyTorch XPU / Transformers / SQLAlchemy |
| `.aeon-reality/` | Armazenamento local de eventos e tensores `.f32` |
| `CLOSED_LOOP_DOCUMENTATION.md` | Documentação do ciclo em malha fechada |
| `AEON_VSCODE_EXTENSION_MODERNIZATION.md` | Guia de integração com extensões locais |

## Configuração Inicial e Variáveis
| Variável | Exemplo / Padrão | Descrição |
| :--- | :--- | :--- |
| `AEON_NUCLEUS_DEVICE` | `xpu` / `cpu` | Dispositivo alvo de execução do núcleo |
| `AEON_CORTEX_LOCAL` | `1` | Habilita execução local do Córtex |
| `AEON_CORTEX_USE_API` | `1` | Roteia chamadas via API HTTP |
| `AEONC_DTYPE` / `AEONC_INT8` | `float16` / `1` | Precisão e quantização INT8 |
| `AUTOLORA_MODEL_PATH` | `/opt/models/...` | Caminho do modelo base para AutoLoRA |
| `DECISION_TRACE_DSN` | `postgresql://...` | DSN do PostgreSQL `swa_matrix` |

## Como Instalar
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Como Iniciar e Verificar
```bash
./venv/bin/python3 -c "import torch, sqlalchemy; print('OK')"
```
