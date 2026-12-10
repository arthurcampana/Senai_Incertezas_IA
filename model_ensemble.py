import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import make_moons


class UncertaintyClassifier:
    def __init__(self, n_models=5, entropy_threshold=0.45):
        self.n_models = n_models
        self.entropy_threshold = entropy_threshold
        # Arquiteturas e regularizacoes variadas garantem diversidade real nas bordas
        configs = [
            {"hidden_layer_sizes": (32, 32), "alpha": 0.5},
            {"hidden_layer_sizes": (64, 16), "alpha": 1.0},
            {"hidden_layer_sizes": (24, 24), "alpha": 0.8},
            {"hidden_layer_sizes": (48, 32), "alpha": 1.2},
            {"hidden_layer_sizes": (16, 16), "alpha": 0.6},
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
        # Cobre amplamente o espaco ao redor dos dados (-20 a 20)
        n_anchors = int(len(X) * 0.5)
        X_anchors = rng.uniform(low=-20.0, high=20.0, size=(n_anchors, X.shape[1]))

        for seed, model in enumerate(self.models):
            # Rotulos conflitantes entre os modelos nas regioes vazias (Outlier Exposure)
            rng_model = np.random.default_rng(seed + 100)
            y_anchors = rng_model.integers(0, 2, size=n_anchors)

            X_aug = np.vstack([X, X_anchors])
            y_aug = np.concatenate([y, y_anchors])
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
