"""
Versao CORRIGIDA do motor de quantificacao de incerteza.

O codigo de `model_ensemble.py` (reproducao fiel da apostila) nao satisfaz 2 dos
3 invariantes quando executado com numpy 2.5 / scikit-learn 1.10 / Python 3.14.
Este arquivo corrige a causa raiz mantendo a mesma arquitetura conceitual
(comite heterogeneo + tanh + Outlier Exposure). As mudancas estao documentadas
em RELATORIO_TECNICO.md, secao 5.

Diferencas em relacao a versao da apostila:
  1. Ruido de ancoragem confinado a um ANEL fora do dominio dos dados (margem de
     2x o meio-span). Na apostila o ruido caia em [-20, 20] e invadia a regiao
     dos dados reais (que vivem em x in [-1.2, 2.3], y in [-0.9, 1.4]),
     elevando a entropia de pontos conhecidos.
  2. Dados reais replicados 5x para dar-lhes mais peso que o ruido, produzindo
     fronteiras nitidas dentro do dominio (entropia baixa em dados conhecidos).
  3. Regularizacao L2 (alpha) reduzida: a alta regularizacao da apostila
     suavizava demais as fronteiras, mantendo a entropia alta no dominio.
  4. Densidade de ancoras aumentada (4x o numero de amostras) para garantir
     divergencia epistemica mesmo em pontos OOD distantes como [15, -15].
"""

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import make_moons


class UncertaintyClassifier:
    def __init__(self, n_models=5, entropy_threshold=0.45):
        self.n_models = n_models
        self.entropy_threshold = entropy_threshold
        # Arquiteturas variadas + regularizacao leve = diversidade sem borrar fronteiras
        configs = [
            {"hidden_layer_sizes": (32, 32), "alpha": 0.01},
            {"hidden_layer_sizes": (64, 16), "alpha": 0.02},
            {"hidden_layer_sizes": (24, 24), "alpha": 0.015},
            {"hidden_layer_sizes": (48, 32), "alpha": 0.03},
            {"hidden_layer_sizes": (16, 16), "alpha": 0.01},
        ]
        self.models = [
            MLPClassifier(
                hidden_layer_sizes=configs[i % len(configs)]["hidden_layer_sizes"],
                activation="tanh",
                alpha=configs[i % len(configs)]["alpha"],
                max_iter=1000,
                random_state=i,
            )
            for i in range(n_models)
        ]

    def fit(self, X, y):
        rng = np.random.default_rng(42)
        lo = X.min(axis=0)
        hi = X.max(axis=0)
        center = (lo + hi) / 2
        span = hi - lo

        # Outlier Exposure em ANEL: ruido somente FORA do dominio dos dados.
        n_anchors = 4 * len(X)
        margin = 2.0  # mantem a vizinhanca dos dados reais livre de ruido
        anchors = []
        while len(anchors) < n_anchors:
            cand = rng.uniform(low=-25.0, high=25.0, size=(n_anchors, X.shape[1]))
            dist = np.abs(cand - center) / (span / 2)
            outside = np.any(dist > (1 + margin), axis=1)
            anchors.extend(cand[outside].tolist())
        X_anchors = np.array(anchors[:n_anchors])

        # Replicacao dos dados reais = mais peso que o ruido => fronteiras nitidas
        real_weight = 5
        X_real = np.repeat(X, real_weight, axis=0)
        y_real = np.repeat(y, real_weight, axis=0)

        for seed, model in enumerate(self.models):
            # Rotulos conflitantes por modelo no espaco vazio (gera divergencia OOD)
            rng_model = np.random.default_rng(seed + 100)
            y_anchors = rng_model.integers(0, 2, size=len(X_anchors))

            X_aug = np.vstack([X_real, X_anchors])
            y_aug = np.concatenate([y_real, y_anchors])
            model.fit(X_aug, y_aug)

    def predict_with_uncertainty(self, X):
        all_probs = np.array([model.predict_proba(X) for model in self.models])

        # 1. Probabilidade media (Consenso do comite)
        mean_probs = np.mean(all_probs, axis=0)

        # 2. Entropia Preditiva (Incerteza Total)
        epsilon = 1e-12
        entropy = -np.sum(mean_probs * np.log(mean_probs + epsilon), axis=1)

        # 3. Incerteza Epistemica (Variancia entre os modelos)
        epistemic_var = np.mean(np.var(all_probs, axis=0), axis=1)

        # 4. Regra de Abstencao (Fallback humano)
        predictions = np.argmax(mean_probs, axis=1)
        abstain = entropy > self.entropy_threshold

        return {
            "predictions": predictions,
            "mean_probs": mean_probs,
            "entropy": entropy,
            "epistemic_uncertainty": epistemic_var,
            "abstain": abstain,
        }


def get_training_data():
    return make_moons(n_samples=600, noise=0.15, random_state=42)
