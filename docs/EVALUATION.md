# Evaluierung & Messwerte (früher im README)

Diese Seite fasst die im Repository dokumentierten diagnostischen Messungen
zusammen. Alle Werte sind **Diagnostik auf öffentlichen Testdatensätzen** –
keine Garantie für eine andere Fotosammlung und kein Identitätsbeweis.

- **Top-1**: Das erste Ergebnis hat die richtige Identität. **Top-5**: Die
  richtige Identität erscheint unter den ersten fünf.
- **Recall**: Anteil gleicher Personen, die eine Schwelle annimmt.
  **False-Accept-Rate**: Anteil verschiedener Personen, die fälschlich
  angenommen werden. Keiner dieser Werte ist die Wahrscheinlichkeit, dass ein
  einzelnes Suchergebnis dieselbe Person ist.
- **AUC** fasst die Trennschärfe über alle Schwellen zusammen; **EER** ist der
  Punkt, an dem False-Accept- und False-Reject-Raten gleich sind.

## Face-Search-Qualität auf Diagnosedatensätzen

| Datensatz und Aufgabe | Modell / Arbeitspunkt | Gemessenes Ergebnis |
| --- | --- | --- |
| LFW-Retrieval-Stichprobe: 299 eingebettete Bilder, 62 Identitäten, Seed 2026 | Buffalo_L | Top-1 99,7 % (1 Fehler); Top-5 99,7 % |
| Dieselbe LFW-Stichprobe | FaceNet512 | Top-1 98,3 % (5 Fehler); Top-5 99,3 % |
| LFW-Paarvergleich: 576 gleiche + 43.975 verschiedene Personen-Paare | Buffalo_L, Schwelle 0,40 | Recall gleiche Personen 87,2 %; 0 verschiedene akzeptiert |
| Dieselbe LFW-Paarmenge | Buffalo_L, Schwelle 0,30 | Recall 95,5 %; 10/43.975 verschiedene akzeptiert (0,023 %) |
| Dieselbe LFW-Paarmenge | FaceNet512, Schwelle 0,60 | Recall 82,8 %; 58/43.975 verschiedene akzeptiert (0,132 %) |
| LFW-Stichprobe: 299 Bilder, 62 Identitäten, Seed 2026 | ArcFace | Top-1 98,0 %; Top-5 99,3 %. Bei 0,40: Recall 83,2 %, False-Accept 0,273 % |
| CFP frontal/Profil: 995 gültige Paare aus 10 Folds | ArcFace | AUC 0,861; EER 22,8 %. Bei 0,40: 110/499 gleich akzeptiert, 1/496 verschieden |
| Dieselbe CFP-Paare | Buffalo_L | AUC 0,796; EER 28,7 %. Bei 0,40: 1/499 gleich, 0/496 verschieden akzeptiert |

Die CFP-Stichprobe forderte 1.000 Paare (je 50 gleiche/verschiedene pro Fold);
eingebettet wurden 1.696 von 1.699 nutzbaren Bildern. Die LFW-Stichprobe
bevorzugt Buffalo_L für diese Retrieval-Aufgabe. CFP zeigt den schwierigeren
Posenwechsel-Fall: Bei der getesteten Schwelle 0,40 verpassen beide Modelle
viele echte Paare. Die Schwelle 0,40 ist daher ein durch diese
LFW-Diagnostik gestützter Startwert, kein universelles oder individuell
kalibriertes Konfidenzniveau. Bildpaare teilen Quellbilder, Fehler sind
korreliert; die LFW-Stichprobe ist kein offizielles Cross-Validierungs-
protokoll. Diese Datensätze belegen keine Leistung für jedes Alter,
jede Demografie, Kamera, Pose oder Sammlung.

Eine frühere LFW-Center-Crop-Stichprobe (299 Bilder, Seed 42) ergab für beide
Modelle 99,3 % Top-1. Eine separate 200-Paar-Vollbild-Stichprobe ergab
Buffalo_L 187/200 gleiche akzeptiert und 0/200 verschiedene bei 0,30;
FaceNet512 185/200 und 0/200 bei 0,50. Aufbau und Crop unterscheiden sich von
der Tabelle – nur unterstützende Diagnostik.

Wiederholung der Retrieval-Messung: optionales `scikit-learn` installieren und
`.venv/bin/python evaluate_face_search.py --lfw-people --max-images 300 --seed 2026`
ausführen. Paarvergleich: `.venv/bin/python evaluate_lfw_pairs.py --pairs-per-class 200`;
mit `--thresholds` weitere Arbeitspunkte prüfen. LFW-Downloads werden außerhalb
des Repositorys zwischengespeichert.

## Vektorsuche-Laufzeit (Benchmark)

Isolierte ChromaDB-Abfrage mit synthetischen 512-dimensionalen Vektoren, je
Größe 100 Anfragen mit bis zu 50 Nachbarn. Ohne Bildladen, Gesichtserkennung
oder Embedding-Erzeugung; Zufallsvektoren messen keine Identitätsgenauigkeit.

| Indizierte Vektoren | Query-Latenz p50 | Query-Latenz p95 |
| ---: | ---: | ---: |
| 1.000 | 8,6 ms | 13,1 ms |
| 10.000 | 25,3 ms | 33,7 ms |
| 100.000 | 166,4 ms | 189,3 ms |

Einmalige lokale Messungen, abhängig von Hardware und Speicher. Auf der
Zielmaschine wiederholen mit `.venv/bin/python benchmark_vector_search.py`.
Die Suche durchsucht nur die lokal indizierten Bilder, nicht das öffentliche Web.

## Weitere Diagnostik

- Größere CFP-Diagnostik: 50 gleiche + 50 verschiedene Paare aus jedem der 10
  offiziellen Folds (1.000 geforderte Paare); Pipeline bewertete 995 Paare mit
  1.696 von 1.699 nutzbaren Bildern (AUC/EER/0,40-Werte in der Tabelle oben).
- Kontrollierter ArcFace-Preprocessing-Pilot (10+10 Paare pro CFP-Fold, Seed
  20261123, 199 gültige Paare): DeepFace-spezifische ArcFace-Normierung
  AUC 0,867/EER 21,6 %, aktuelle `base`-Normierung AUC 0,869/EER 21,1 %; bei
  0,40 akzeptierten sie 21/99 bzw. 26/99 echte Paare, jeweils 0/100
  verschiedene. Kein Anlass, ArcFace-Preprocessing zu ändern.
- Gruppierungsschwellen sind modellabhängig: Mit ArcFace verschmolz die
  bestehende 0,35-Schwelle 62 Identitäten zu 35 Gruppen (6,8 % Pairwise-
  Precision). Bei 0,55: 100 % Precision, 64,8 % Recall, aber 127 Gruppen.
  Buffalo_L-Gruppierungsschwelle nicht für ArcFace wiederverwenden.
- CFP-Vergleich wiederholen/ausbauen:
  `.venv/bin/python evaluate_cfp_pairs.py /pfad/zu/cfp --pairs-per-class 50 --seed 20261123 --models Buffalo_L ArcFace --thresholds 0.30,0.35,0.40,0.45,0.50 --embedding-cache /pfad/cache.npz --output /pfad/ergebnis.json`.
  `--pairs-per-class 0` nutzt alle 7.000 offiziellen Paare. Der optionale Cache
  enthält abgeleitete Embeddings – lokal halten und danach löschen.
- Diese Diagnostik belegt keine Web-Scale-Leistung und keinen Vergleich mit
  kommerziellen Diensten. Qualität hängt von Quellbildern, Gesichtsgröße,
  Pose, Licht und indexierter Sammlung ab. Ergebnisse manuell prüfen, nie als
  Identitätsbeweis oder für Entscheidungen mit hoher Tragweite nutzen.

## Eigene Sammlung auswerten

Bilder in je ein Unterverzeichnis pro Identität legen und ausführen:

```bash
python evaluate_face_search.py data/demo_images
```

Der Bericht umfasst Erkennungsabdeckung, Top-1/Top-5-Retrieval sowie
Recall vs. False-Accept an gewählten Schwellen. Die enthaltene 32-Bilder-
Stichprobe erreichte 100 % Top-1 und Top-5. Bilder mit null oder mehreren
erkannten Gesichtern gehen nicht in die Identitätsbewertung ein.
