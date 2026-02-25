# House Price Prediction with Machine Learning

## Problem

Ziel dieses Projekts ist es, Immobilienpreise anhand struktureller und standortbezogener Merkmale vorherzusagen.
Es handelt sich um ein Regressionsproblem mit kontinuierlichem Zielwert.

Die zentrale Fragestellung lautet:

Welche Faktoren beeinflussen den Preis einer Immobilie und wie gut lässt sich dieser Preis durch ein lineares Modell approximieren?

⸻

## Daten

Da keine realen Immobiliendaten zur Verfügung standen, wurde ein synthetischer Datensatz mit 10.000 Beobachtungen erzeugt.
Die Preislogik basiert auf realistischen Annahmen und enthält zusätzlich zufällige Streuung (Noise), um Marktschwankungen zu simulieren.

Berücksichtigte Merkmale:
	•	size_m2 – Wohnfläche
	•	num_rooms – Anzahl der Zimmer
	•	location_score – Lagebewertung (1–10)
	•	age_of_building – Alter des Gebäudes
	•	renovated – Renovierungsstatus (0/1)
	•	has_balcony – Balkon vorhanden (0/1)
	•	has_garage – Garage vorhanden (0/1)
	•	has_parking – Parkplatz vorhanden (0/1)

Der Zielwert ist:
	•	price – Immobilienpreis in Euro

⸻

## Modell

Als Basismodell wurde eine Lineare Regression verwendet.

Die Trainings- und Testdaten werden mithilfe von train_test_split getrennt.
Ein fester random_state stellt sicher, dass die Ergebnisse reproduzierbar sind.

Das Modell lernt die linearen Zusammenhänge zwischen den Eingangsmerkmalen und dem Preis.

⸻

## Evaluation

Zur Bewertung des Modells werden folgende Metriken verwendet:
	•	MAE (Mean Absolute Error) – durchschnittliche absolute Abweichung in Euro
	•	RMSE (Root Mean Squared Error) – stärker gewichtete Fehlergröße
	•	R² (Bestimmtheitsmaß) – erklärte Varianz des Zielwerts

Beispielausgabe:
```
MAE: 32,030 €
RMSE: 39,349 €
R²: 0.9582
```

Interpretation:

Ein MAE von ca. 32.000 € entspricht einer durchschnittlichen Abweichung von etwa 8–9 % bezogen auf den mittleren Immobilienpreis (~375.000 €).
Der hohe R²-Wert ist aufgrund der synthetisch linearen Datenstruktur erwartbar.

⸻

## Interpretation der Modellkoeffizienten

Da eine lineare Regression verwendet wird, lassen sich die Einflussgrößen direkt interpretieren.
Beispielsweise zeigt ein negativer Koeffizient beim Alter des Gebäudes einen wertmindernden Effekt, während Renovierung oder Garage einen positiven Einfluss auf den Preis haben.

⸻

## Projektstruktur
	•	data.py – Generierung des synthetischen Datensatzes
	•	model.py – Training des Regressionsmodells
	•	evaluation.py – Berechnung der Metriken
	•	main.py – Orchestrierung des gesamten Workflows

⸻

## Ausführung

## Ausführung

```bash
pip install -r requirements.txt
python main.py
```

## Mögliche Erweiterungen
	•	Cross-Validation
	•	Ridge- oder Lasso-Regression
	•	Residualanalyse
	•	Feature-Korrelationsanalyse
	•	Vergleich mit nicht-linearen Modellen
