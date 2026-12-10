# Relatório Técnico — Testes de Incerteza em Sistemas com Inteligência Artificial

**Disciplina:** Qualidade e Teste de Software
**Professor:** MSc. Hugo Menezes Barra — UniSENAI
**Tema:** Engenharia de Qualidade e Confiabilidade em IA — quantificação de incerteza e *quality gates* de MLOps
**Ambiente:** Python 3.14.3 · numpy 2.5.5 · scikit-learn 1.10.0 · pytest 9.2.0 (Windows)
**Repositório (GitHub):** https://github.com/arthurcampana/Senai_Incertezas_IA

---

## 1. Objetivo

Construir e testar um classificador que, além de prever uma classe, informa **o
quanto confia** em cada previsão. Em sistemas críticos (crédito, triagem clínica,
fraude), um modelo que acerta 95% das vezes mas erra os 5% restantes com 99,9% de
convicção é um risco operacional: ninguém é alertado para revisar os casos
perigosos. A solução é medir a incerteza e **abster-se automaticamente**,
encaminhando o caso duvidoso para um humano (*Human-in-the-Loop*).

O laboratório reproduz, de forma intencional, o fenômeno da **extrapolação
superconfiante** (*overconfident extrapolation*, Hein et al., 2019) e aplica uma
correção arquitetural. A qualidade é verificada por três testes automatizados que
funcionam como barreiras de deploy (*quality gates*).

## 2. Fundamentos das métricas

Dado um comitê (*Deep Ensemble*) de `M` modelos independentes, para uma entrada `x`:

- **Consenso (probabilidade média):** `p̄(y=c|x) = (1/M) Σ_m p_m(y=c|x)`.
- **Entropia preditiva (incerteza total):** `H(y|x) = − Σ_c p̄(y=c|x) · ln p̄(y=c|x)`.
  Em classificação binária varia de `0.00` (certeza absoluta) a `ln 2 ≈ 0.6931`
  (chute puro, 50/50).
- **Variância preditiva (incerteza epistêmica):** `(1/C) Σ_c Var_m[p_m(y=c|x)]`.
  Mede o quanto os modelos **discordam** entre si. Zero = todos concordam;
  alto = divergência (sinal de dado inédito/OOD).
- **Abstenção (predição seletiva):** o sistema abstém-se quando `H(y|x) > τ`.
  Aqui `τ = 0.45`. Reduzir `τ` diminui a cobertura automática mas reduz os erros
  graves em produção.

Duas fontes de incerteza são separadas de propósito:

| | Incerteza aleatória (dados) | Incerteza epistêmica (modelo) |
|---|---|---|
| Origem | ruído, sobreposição de classes | falta de dados naquela região (OOD) |
| Redutível? | não, nem com dados infinitos | sim, coletando mais amostras |
| Ação | sinaliza ambiguidade | dispara revisão humana |

## 3. Metodologia

1. Dados de treino: `make_moons(n_samples=600, noise=0.15, random_state=42)` —
   duas luas entrelaçadas (Classe 0 = Baixo Risco, Classe 1 = Alto Risco). Os
   dados reais ocupam uma faixa pequena: `x ∈ [−1.23, 2.32]`, `y ∈ [−0.89, 1.41]`.
2. Comitê de 5 `MLPClassifier` com arquiteturas diferentes, ativação `tanh` e
   regularização L2.
3. *Outlier Exposure*: injeção de pontos de ruído com rótulos aleatórios por
   modelo, para que o comitê **divirja** no espaço vazio.
4. Três cenários de produção são avaliados: Cliente Padrão `[0.1, 0.2]` (conhecido),
   Cliente Fronteira `[0.5, 0.25]` (ambíguo) e Cliente Anômalo `[8.5, −6.0]` (OOD).
5. Três testes `pytest` verificam invariantes estatísticos de segurança.

## 4. Resultados — versão da apostila (`model_ensemble.py`)

### 4.1 Execução dos testes

```
$ pytest test_incerteza.py -v
test_incerteza.py::test_baixa_incerteza_em_dados_conhecidos  FAILED  [ 33%]
test_incerteza.py::test_alta_incerteza_e_abstencao_em_dados_ood  PASSED  [ 66%]
test_incerteza.py::test_consistencia_incerteza_epistemica  FAILED  [100%]

==== 2 failed, 1 passed in 6.58s ====
```

**Falha 1 — `test_baixa_incerteza_em_dados_conhecidos`:**
```
assert np.all(res["entropy"] < 0.25)
E   assert np.False_
E    +  where ... = np.all(array([0.44822216, 0.47630428]) < 0.25)
```
Os pontos conhecidos `[0,0]` e `[1,0.5]` saíram com entropia ~0.45–0.48, acima do
limite de 0.25. O sistema trataria clientes claramente dentro do padrão como
duvidosos.

**Falha 2 — `test_consistencia_incerteza_epistemica`:**
```
assert epistemic_out > epistemic_in
E   assert np.float64(0.0036386...) > np.float64(0.0228713...)
```
A divergência no ponto OOD `[15, −15]` (0.0036) ficou **menor** que no ponto
conhecido `[0.2, 0.1]` (0.0229). O comitê concorda demais justamente onde deveria
discordar.

### 4.2 Simulação de produção

```
Cliente Padrão (Conhecido)    [0.31, 0.69]  H=0.6158  epist=0.0396  -> REVISÃO HUMANA
Cliente Fronteira (Ambíguo)   [0.52, 0.48]  H=0.6927  epist=0.0004  -> REVISÃO HUMANA
Cliente Anômalo (OOD)         [0.50, 0.50]  H=0.6931  epist=0.0142  -> REVISÃO HUMANA
```
O cliente **padrão**, que deveria receber decisão automática, foi mandado para
revisão humana — a cobertura automática despenca para zero e o sistema fica inútil
na prática.

### 4.3 Causa raiz

A observação aqui difere do diagnóstico da apostila (que descreve variância
exatamente zero por saturação da `tanh`). Com numpy 2.5 / scikit-learn 1.10 os
valores não zeram, mas o padrão qualitativo do erro é o mesmo e tem **uma causa
dominante adicional**: a **ancoragem de ruído mal escalada**.

- Os dados reais vivem em `x ∈ [−1.2, 2.3]`, `y ∈ [−0.9, 1.4]`.
- A apostila injeta `n_anchors = 0.5 × len(X) = 300` pontos de ruído **uniformes
  em `[−20, 20]`**, com rótulos aleatórios.
- Boa parte desse ruído cai **em cima ou ao lado dos dados reais**. O comitê passa
  a ver rótulos conflitantes perto de clientes conhecidos, o que **eleva a entropia
  dentro do domínio** (Falha 1).
- No espaço muito distante (`[15, −15]`), a `tanh` satura e todos os modelos
  convergem para a mesma saída, **zerando a divergência** justamente no OOD
  (Falha 2).

Fatores contribuintes já citados na literatura e na apostila: `tanh`/`ReLU` sem
contenção da extrapolação, viés indutivo compartilhado entre redes semelhantes, e
ausência de pontos de ancoragem bem posicionados.

## 5. Correção aplicada (`model_ensemble_corrigido.py`)

Quatro mudanças, mantendo a arquitetura conceitual (comitê heterogêneo + `tanh` +
*Outlier Exposure*):

1. **Ruído em anel, fora do domínio.** O ruído de ancoragem só é aceito se cair
   além de uma margem de `2×` o meio-span dos dados. A vizinhança imediata dos
   clientes reais fica limpa → fronteiras nítidas no domínio conhecido.
2. **Peso maior aos dados reais.** Os dados reais são replicados 5×, dominando o
   ruído durante o treino. Isso derruba a entropia dentro do domínio.
3. **Regularização L2 reduzida** (`alpha` de ~0.5–1.2 para ~0.01–0.03). A
   regularização forte da apostila borrava as fronteiras e segurava a entropia alta.
4. **Mais âncoras** (`4× len(X)`), cobrindo melhor o espaço aberto para garantir
   divergência epistêmica mesmo em OOD distante.

### 5.1 Execução dos testes

```
$ pytest test_incerteza_corrigido.py -v
test_incerteza_corrigido.py::test_baixa_incerteza_em_dados_conhecidos  PASSED  [ 33%]
test_incerteza_corrigido.py::test_alta_incerteza_e_abstencao_em_dados_ood  PASSED  [ 66%]
test_incerteza_corrigido.py::test_consistencia_incerteza_epistemica  PASSED  [100%]

==== 3 passed in 13.40s ====
```

Valores medidos:

| Invariante | Antes | Depois | Exigência |
|---|---|---|---|
| Entropia em dados conhecidos | 0.448 / 0.476 | **0.007 / 0.020** | `< 0.25` |
| Abstenção em OOD | abstém | **abstém** | abstém |
| Epistêmica OOD vs. in-dist | 0.0036 < 0.0229 ✗ | **4.4e-4 > 2.1e-6** ✓ | OOD > in |

### 5.2 Simulação de produção (corrigida)

```
Cliente Padrão (Conhecido)    [0.00, 1.00]  H=0.0201  epist=0.0000  -> DECISÃO AUTOMÁTICA
Cliente Fronteira (Ambíguo)   [0.76, 0.24]  H=0.5499  epist=0.0034  -> REVISÃO HUMANA
Cliente Anômalo (OOD)         [0.49, 0.51]  H=0.6927  epist=0.0005  -> REVISÃO HUMANA
```

O comportamento agora bate com a tabela de expectativas da apostila: decisão
automática para o caso claro, revisão humana para o ambíguo e para o anômalo.

## 6. Conclusões (item 2 da tarefa)

1. **A métrica Softmax, sozinha, não é confiança.** É uma estimativa pontual
   condicionada aos parâmetros; não garante que a entrada pertence ao domínio
   conhecido. Fora da distribuição ela pode ser alta e errada ao mesmo tempo.

2. **O ensemble é necessário mas não suficiente.** Redes parecidas, treinadas nos
   mesmos dados, extrapolam na mesma direção e produzem **falso consenso**. A
   diversidade precisa ser forçada (arquiteturas diferentes + *Outlier Exposure*).

3. **O posicionamento do *Outlier Exposure* é decisivo.** Jogar ruído em cima dos
   dados reais sabota o modelo dentro do domínio (entropia alta onde deveria ser
   baixa); confiná-lo ao espaço vazio ao redor dos dados é o que faz o mecanismo
   funcionar. Esta foi a diferença entre 1/3 e 3/3 testes passando.

4. **Testes estatísticos funcionam como *quality gates*.** Os três invariantes
   capturaram, de forma automática e reprodutível, uma falha de segurança que não
   aparece na acurácia agregada. Em MLOps isso bloquearia o deploy de um modelo
   superconfiante antes de ele chegar à produção.

5. **Reprodutibilidade depende do ambiente.** O código da apostila não reproduz o
   resultado esperado nas versões atuais (numpy 2.5 / scikit-learn 1.10). Fixar
   versões (`requirements.txt`) é parte da qualidade do software de IA.

## 7. O que poderia ser feito (trabalhos futuros)

- **Calibração explícita:** medir ECE e *Brier Score* e aplicar *temperature
  scaling* para alinhar confiança declarada com acurácia real.
- **Métodos de incerteza mais fortes:** *MC Dropout*, *Deep Ensembles* maiores,
  ou redes evidenciais; comparar custo versus qualidade da incerteza.
- **Detecção OOD dedicada:** Mahalanobis, *energy-based* ou *k-NN* no espaço de
  features, em vez de depender só da variância do ensemble.
- **Curva cobertura × risco:** varrer `τ` e escolher o limiar por custo de erro do
  negócio, em vez de um valor fixo (0.45).
- **Validação cruzada e seeds múltiplas:** repetir os testes com várias sementes
  para medir a estabilidade dos invariantes e evitar aprovação por sorte.
- **Dados reais:** validar o pipeline fora do `make_moons`, com dados tabulares de
  crédito/fraude e *drift* de distribuição ao longo do tempo.
- **Testes de propriedade e CI:** rodar a suíte em GitHub Actions como gate
  obrigatório de *pull request*.

## 8. Como reproduzir

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python sim_producao.py
python sim_producao_corrigido.py
pytest test_incerteza.py -v            # 2 failed, 1 passed (esperado)
pytest test_incerteza_corrigido.py -v  # 3 passed
```

## 9. Referências

- Hein, M., Andriushchenko, M., Bitterwolf, J. (2019). *Why ReLU Networks Yield
  High-Confidence Predictions Far Away from the Training Data*. CVPR.
- Lakshminarayanan, B., Pritzel, A., Blundell, C. (2017). *Simple and Scalable
  Predictive Uncertainty Estimation using Deep Ensembles*. NeurIPS.
- Guo, C. et al. (2017). *On Calibration of Modern Neural Networks*. ICML.
- Barra, H. M. *Testes de Incerteza em Sistemas com Inteligência Artificial*
  (apostila da disciplina).
