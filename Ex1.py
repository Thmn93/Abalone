from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def format_confusion_matrix(cm: list[list[int]]) -> str:
	return "\n".join(" ".join(f"{value:4d}" for value in row) for row in cm)


def save_confusion_image(
	cm: list[list[int]], labels: list[int], output_path: str, title: str
) -> None:
	cm_array = np.array(cm)
	fig, ax = plt.subplots(figsize=(14, 12))
	display = ConfusionMatrixDisplay(confusion_matrix=cm_array, display_labels=labels)
	display.plot(cmap="Blues", values_format="d", ax=ax, colorbar=True)
	ax.set_title(title)
	plt.setp(ax.get_xticklabels(), rotation=90, ha="center")
	fig.tight_layout()
	fig.savefig(output_path, dpi=180)
	plt.close(fig)


def show_confusion_popup(cm: list[list[int]], labels: list[int], title: str) -> None:
	cm_array = np.array(cm)
	fig, ax = plt.subplots(figsize=(14, 12))
	display = ConfusionMatrixDisplay(confusion_matrix=cm_array, display_labels=labels)
	display.plot(cmap="Blues", values_format="d", ax=ax, colorbar=True)
	ax.set_title(title)
	plt.setp(ax.get_xticklabels(), rotation=90, ha="center")
	fig.tight_layout()
	plt.show(block=True)


def main() -> None:
	# 1) Base de dados: Abalone (UCI)
	abalone = fetch_ucirepo(id=1)

	X = abalone.data.features.copy()
	y_df = abalone.data.targets.copy()

	# Alvo da página oficial: Rings
	y = y_df["Rings"].astype(int)

	# One-hot encoding para variável categórica 'Sex'
	X_encoded = pd.get_dummies(X, drop_first=False)

	# 2) Split 80/20
	X_train, X_test, y_train, y_test = train_test_split(
		X_encoded, y, test_size=0.2, random_state=42
	)

	hidden_layer_options = [
		(10,),
		(20,),
		(50,),
		(100,),
		(200,),
		(10, 10),
		(20, 20),
		(50, 50),
	]
	max_iter_options = [200, 500]
	fixed_activation = "relu"
	fixed_learning_rate = "constant"

	all_labels = sorted(y.unique())
	runs = list(product(hidden_layer_options, max_iter_options))

	print("=" * 100)
	print("EXPERIMENTO MLP - BASE ABALONE")
	print("=" * 100)
	print(f"Nome da base: {abalone.metadata.get('name')}")
	print(f"Site de origem: {abalone.metadata.get('repository_url')}")
	print(f"Tarefas informadas na base: {abalone.metadata.get('tasks')}")
	print("Variavel alvo (y): Rings")
	print(f"Amostras totais: {len(X_encoded)}")
	print(f"Treinamento: {len(X_train)} | Teste: {len(X_test)}")
	print("=" * 100)

	results = []

	for idx, (hidden_layers, max_iter) in enumerate(runs, start=1):
		model = Pipeline(
			steps=[
				("scaler", StandardScaler()),
				(
					"mlp",
					MLPClassifier(
						hidden_layer_sizes=hidden_layers,
						activation=fixed_activation,
						solver="adam",
						learning_rate=fixed_learning_rate,
						max_iter=max_iter,
						early_stopping=True,
						n_iter_no_change=20,
						random_state=42,
					),
				),
			]
		)

		model.fit(X_train, y_train)
		y_pred = model.predict(X_test)

		accuracy = accuracy_score(y_test, y_pred)
		cm = confusion_matrix(y_test, y_pred, labels=all_labels)

		mlp = model.named_steps["mlp"]
		stopped_by_no_improvement = mlp.n_iter_ < max_iter

		result = {
			"rodada": idx,
			"hidden_layers": hidden_layers,
			"activation": fixed_activation,
			"max_iter": max_iter,
			"learning_rate": fixed_learning_rate,
			"n_iter_real": mlp.n_iter_,
			"stopped_by_no_improvement": stopped_by_no_improvement,
			"accuracy": accuracy,
			"confusion_matrix": cm.tolist(),
		}
		results.append(result)

		image_path = f"matriz_confusao_rodada_{idx:02d}.png"
		save_confusion_image(
			result["confusion_matrix"],
			all_labels,
			image_path,
			f"Matriz de Confusao - Rodada {idx}",
		)
		print(f"Imagem salva: {image_path}")
		print(f"Abrindo popup da matriz de confusao da rodada {idx}...")
		show_confusion_popup(
			result["confusion_matrix"],
			all_labels,
			f"Matriz de Confusao - Rodada {idx} (Popup)",
		)

		print(
			f"Rodada {idx:>2}/{len(runs)} | hidden_layers={hidden_layers} | "
			f"max_iter={max_iter} | epocas={mlp.n_iter_} | acuracia={accuracy:.4f}"
		)

	best_result = max(results, key=lambda item: item["accuracy"])

	# 3) Tabela-resumo no terminal (sem relatório externo)
	print("\n" + "=" * 100)
	print("TABELA-RESUMO DE ACURACIA")
	print("=" * 100)
	print(
		f"{'Rodada':>6}  {'Arquitetura':<12}  {'Ativacao':<8}  {'max_iter':>8}  {'learning_rate':<13}  {'epocas':>6}  {'acuracia':>8}"
	)
	print("-" * 100)
	for result in results:
		print(
			f"{result['rodada']:>6}  {str(result['hidden_layers']):<12}  {result['activation']:<8}  "
			f"{result['max_iter']:>8}  {result['learning_rate']:<13}  {result['n_iter_real']:>6}  {result['accuracy']:.4f}"
		)

	print("\n" + "=" * 100)
	print("CONCLUSAO")
	print("=" * 100)
	print(
		"Melhor conjunto de parametros: "
		f"hidden_layers={best_result['hidden_layers']}, "
		f"activation={best_result['activation']}, "
		f"max_iter={best_result['max_iter']}, "
		f"learning_rate={best_result['learning_rate']}"
	)
	print(f"Melhor acuracia: {best_result['accuracy']:.4f}")
	print(f"Rodada da melhor matriz de confusao: {best_result['rodada']}")

	image_path = "matriz_confusao_melhor_rodada.png"
	save_confusion_image(
		best_result["confusion_matrix"],
		all_labels,
		image_path,
		"Matriz de Confusao - Melhor Rodada (Abalone)",
	)
	print(f"Imagem da matriz de confusao salva em: {image_path}")
	print("Abrindo popup da melhor matriz de confusao...")
	show_confusion_popup(
		best_result["confusion_matrix"],
		all_labels,
		"Matriz de Confusao - Melhor Rodada (Popup)",
	)

	print("\n" + "=" * 100)
	print("EXECUCAO FINALIZADA")
	print("Resultados exibidos diretamente no terminal")
	print("=" * 100)


if __name__ == "__main__":
	main()
