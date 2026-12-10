import numpy as np
from model_ensemble_corrigido import UncertaintyClassifier, get_training_data

# 1. Treinamento do comite (versao corrigida)
X_train, y_train = get_training_data()
ia_system = UncertaintyClassifier(n_models=5, entropy_threshold=0.45)
ia_system.fit(X_train, y_train)

# 2. Cenarios simulados em producao
cenarios = {
    "Cliente Padrao (Conhecido)": np.array([[0.1, 0.2]]),
    "Cliente Fronteira (Ambiguo)": np.array([[0.5, 0.25]]),
    "Cliente Anomalo (Fora do Padrao/OOD)": np.array([[8.5, -6.0]]),
}

print("=" * 68)
print("SIMULACAO DE MONITORAMENTO DE INCERTEZA EM PRODUCAO (CORRIGIDO)")
print("=" * 68)

for nome, amostra in cenarios.items():
    res = ia_system.predict_with_uncertainty(amostra)
    prob = res["mean_probs"][0]
    entropia = res["entropy"][0]
    epistemica = res["epistemic_uncertainty"][0]
    abster = res["abstain"][0]

    status = "ENVIAR PARA REVISAO HUMANA" if abster else "DECISAO AUTOMATICA"

    print(f"\nCenario: {nome}")
    print(f" -> Probabilidades [Classe 0, Classe 1]: [{prob[0]:.2f}, {prob[1]:.2f}]")
    print(f" -> Entropia Total: {entropia:.4f} | Divergencia Epistemica: {epistemica:.4f}")
    print(f" -> Acao do Sistema: {status}")
