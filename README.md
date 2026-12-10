# Testes de Incerteza em Sistemas com IA

Laboratório de Engenharia de Qualidade e Confiabilidade em IA — quantificação de
incerteza (aleatória vs. epistêmica) num comitê de redes neurais (Deep Ensemble)
com arquitetura *Human-in-the-Loop*, protegida por testes automatizados que
funcionam como *quality gates* de MLOps.

Disciplina: Qualidade e Teste de Software — Prof. MSc. Hugo Menezes Barra (UniSENAI).

## O que o projeto faz

Um comitê de 5 redes `MLPClassifier` é treinado sobre o conjunto sintético
`make_moons` (duas classes: Baixo Risco / Alto Risco). Para cada entrada, o
sistema calcula:

- **Probabilidade média** do comitê (consenso);
- **Entropia preditiva** (incerteza total);
- **Variância entre modelos** (incerteza epistêmica);
- **Abstenção automática**: se a entropia passa de um limiar `τ`, o caso é
  encaminhado para revisão humana em vez de decisão automática.

O objetivo pedagógico é reproduzir e corrigir a **extrapolação superconfiante**
(*overconfident extrapolation*): modelos que, longe dos dados de treino, emitem
respostas erradas com 100% de confiança.

## Estrutura

| Arquivo | Descrição |
|---|---|
| `model_ensemble.py` | Motor conforme a apostila (reprodução fiel). |
| `sim_producao.py` | Simulação de produção usando o motor da apostila. |
| `test_incerteza.py` | Suíte de 3 invariantes aplicada ao motor da apostila. |
| `model_ensemble_corrigido.py` | Motor com a causa raiz corrigida. |
| `sim_producao_corrigido.py` | Simulação de produção com o motor corrigido. |
| `test_incerteza_corrigido.py` | Mesma suíte aplicada ao motor corrigido (passa 3/3). |
| `RELATORIO_TECNICO.md` | Relatório técnico completo (teoria, resultados, conclusões). |
| `requirements.txt` | Versões exatas das dependências usadas. |

## Como executar

```powershell
# 1. Ambiente virtual
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate         # Linux / macOS

# 2. Dependências
pip install -r requirements.txt
# ou: pip install numpy scikit-learn pytest

# 3. Simulações
python sim_producao.py              # versão da apostila
python sim_producao_corrigido.py    # versão corrigida

# 4. Testes
pytest test_incerteza.py -v             # 2 falham (ver relatório)
pytest test_incerteza_corrigido.py -v   # 3 passam
pytest -v                               # suíte completa
```

## Resultado resumido

| Teste | Apostila (`test_incerteza.py`) | Corrigido (`test_incerteza_corrigido.py`) |
|---|---|---|
| Baixa incerteza em dados conhecidos | **FALHA** | PASSA |
| Abstenção em dados OOD | PASSA | PASSA |
| Incerteza epistêmica maior em OOD | **FALHA** | PASSA |

Detalhes, números e a análise da causa raiz estão em
[`RELATORIO_TECNICO.md`](RELATORIO_TECNICO.md).

## Ambiente de referência

Python 3.14.3, numpy 2.5.5, scikit-learn 1.10.0, pytest 9.2.0 (Windows).
