# Klassische und moderne Modelle zur Erkennung von Architekturstilen

Vergleich von HOG + SVM, ResNet18 und Swin-Tiny anhand von fünf Baustilen.

**Simon Benedict** · Maschinelles Sehen · SoSe 2026 · Prof. Dr. Hildebrand

## Poster und Slides

- [Finales A2-Poster (PDF)](poster/Architekturstile_Poster_A2.pdf)
- [Zusatzfolien für Rückfragen (PDF)](poster/Architekturstile_Poster_Zusatz.pdf)

## Projektidee

Das Projekt vergleicht drei Verfahren, die Bilder fünf Architekturstilen zuordnen:

- **Klassischer Ansatz:** Histogram of Oriented Gradients (HOG) zur
  Merkmalsextraktion und eine lineare Support Vector Machine (SVM) zur
  Klassifikation
- **Convolutional Neural Network:** ResNet18
- **Hierarchischer Vision Transformer:** Swin-Tiny

Der Schwerpunkt liegt auf Fehlern und Modellunterschieden, nicht auf einem
State-of-the-Art-Ergebnis. Der Macro-F1-Wert ist die Hauptmetrik. Er bildet den
Mittelwert aus den fünf klassenweisen F1-Werten. Die Auswertung untersucht
außerdem typische Verwechslungen und die Bereiche, die Explainability-Heatmaps
markieren.

## Related Work und Datensatz

Der [Architectural Styles Dataset](https://www.kaggle.com/datasets/dumitrux/architectural-styles-dataset)
enthält 10.113 Bilder aus 25 Baustilen. Er verbindet Bilder aus Google Images
mit dem Datensatz von Xu et al. (2014).

Das Projekt verwendet fünf Klassen: Gotik, Romanik, Barock, Bauhaus und
International. Gotik und Romanik bilden bewusst ein schwieriges historisches
Klassenpaar. Bauhaus und International bilden das entsprechende moderne
Klassenpaar.

| Datenbestand | Bilder |
| --- | ---: |
| Ausgangsbilder | 1.820 |
| manuell geprüft | 461 |
| entfernt | 74 |
| akzeptiert | 1.746 |
| Training | 1.446 |
| Validierung | 100 |
| Test | 200 |

Validierungs- und Testset sind ausgeglichen. Das Validierungsset enthält 20
Bilder pro Klasse. Das Testset enthält 40 Bilder pro Klasse.

Die manuelle Prüfung umfasste alle Validierungs- und Testbilder. Im Training
beschränkte sich die Prüfung auf auffällige Bilder und Stichproben.

Für die fachliche Einordnung des Projekts sind vor allem drei Arbeiten relevant:

- [Xu et al. (2014)](https://doi.org/10.1007/978-3-319-10590-1_39)
  führen den Datensatz mit 25 Baustilen ein und untersuchen Beziehungen zwischen
  den Klassen.
- [Barz und Denzler (2021)](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/eccbc87e4b5ce2fe28308fd9f2a7baf3-Abstract-round2.html)
  zeigen mit WikiChurches, wie feine Stilunterschiede, wechselnde Perspektiven
  und unterschiedlich genaue Labels die Klassifikation erschweren.
- [Lamas et al. (2021)](https://doi.org/10.1016/j.neucom.2020.09.041)
  verbinden Stilklassifikation mit fachlich annotierten Bauelementen. Diese
  Verbindung ist für die Explainability-Analyse besonders relevant.

Die methodischen Grundlagen sind:

- [HOG](https://doi.org/10.1109/CVPR.2005.177) berechnet lokale
  Gradientenverteilungen nach manuell entworfenen Regeln.
- [ResNet](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)
  lernt Bildmerkmale mit Faltungsoperationen und Residualverbindungen.
- [Swin Transformer](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html)
  lernt hierarchische Bildmerkmale mit verschobenen lokalen Fenstern.
- [Grad-CAM](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
  erstellt klassenbezogene Heatmaps aus den Feature-Maps eines Modells.
- [Occlusion Sensitivity](https://arxiv.org/abs/1311.2901) misst, wie das
  Abdecken einzelner Bildbereiche den Modellwert verändert.

## Vorgehen

1. **Daten prüfen und aufteilen.** Die Prüfung erfasste Bildqualität, Labels
   und auffällige Motive. Die
   [automatische Duplikaterkennung](src/archstyle/audit.py) kombiniert
   SHA-256-Prüfsummen für identische Dateien mit einem Perceptual Hash (dHash)
   für visuell ähnliche Bilder. Die
   [Datenaufteilung](src/archstyle/split.py#L19-L76) verteilt erkannte Duplikate
   nicht auf verschiedene Sets und verhindert so Data Leakage.

2. **Drei Modellfamilien trainieren.** Der klassische Ansatz skaliert die
   Bilder auf 128 × 128 Pixel, berechnet
   [HOG-Merkmale](src/archstyle/features_hog.py#L79-L91) und trainiert darauf
   eine lineare SVM. Eine Mehrheitsbaseline zeigt, welchen Wert eine Vorhersage
   ohne Bildauswertung erreicht. Für das
   [ResNet18-Training](src/archstyle/train_resnet.py#L46-L270) und das
   [Swin-Tiny-Training](src/archstyle/train_swin.py#L49-L279) werden Bilder mit
   224 × 224 Pixeln verwendet. Beide Modelle starten mit ImageNet-Gewichten.
   Zuerst wird nur der neue Klassifikationskopf trainiert, danach das gesamte
   Modell. Zufällige Ausschnitte, Spiegelungen und leichte Farbänderungen
   variieren die Trainingsbilder.

3. **Konfigurationen mit den Validierungsdaten auswählen.** Für die SVM wurden
   drei C-Werte verglichen. Bei ResNet18 und Swin-Tiny bestimmte der
   Validierungs-Macro-F1 in drei Läufen mit unterschiedlichen Seeds jeweils den
   besten Checkpoint. Die
   [finale Konfiguration](src/archstyle/final_evaluation.py#L76-L172) legt die
   Zahl der Fine-Tuning-Epochen auf den Median der drei ausgewählten Werte fest.
   So hängt die finale Trainingsdauer nicht von einem einzelnen zufälligen Lauf
   ab. Die Testdaten blieben bei dieser Auswahl gesperrt.

4. **Finale Modelle trainieren und einmal testen.** Nach der Auswahl wurden
   Training und Validierung zu 1.546 Bildern zusammengeführt. Die Modelle
   wurden mit den festgelegten Einstellungen neu trainiert. Die
   [finale Auswertung](src/archstyle/final_evaluation.py#L302-L478) bewertete sie
   anschließend einmal auf den 200 zuvor ungenutzten Testbildern. Die
   Testergebnisse dienten nur noch der Auswertung, nicht weiteren Änderungen am
   Training.

5. **Leistung, Fehler und Heatmaps analysieren.** Die Auswertung vergleicht
   Macro-F1, klassenweise Kennzahlen und Fehlermatrizen. Für die finalen
   ResNet18- und Swin-Tiny-Modelle erzeugte die
   [Explainability-Pipeline](src/archstyle/interpretability.py#L1086-L1281)
   Grad-CAM- und Occlusion-Sensitivity-Heatmaps für alle 200 Testbilder.
   Die Analyse vergleicht die markierten Bildbereiche zwischen Verfahren und
   Modellen. Activation Maximization ergänzt sie um synthetische Muster, die
   bestimmte Klassen oder interne Kanäle des eingefrorenen Modells aktivieren.

[Konfigurationen](configs/), die [Implementierung](src/archstyle/) und die
[Notebooks](notebooks/) dokumentieren den vollständigen Ablauf.

## Ergebnisse und Auswertung

### Klassifikation

| Modell | Accuracy im Test | Macro-F1 im Test |
| --- | ---: | ---: |
| Mehrheit | 0,200 | 0,067 |
| HOG + SVM | 0,480 | 0,471 |
| **ResNet18** | **0,885** | **0,884** |
| Swin-Tiny | 0,840 | 0,836 |

ResNet18 erzielt im finalen Test den höchsten Macro-F1. Beide neuronalen
Modelle übertreffen HOG + SVM deutlich.

Die Validierung lässt noch keinen deutlichen Unterschied zwischen ResNet18 und
Swin-Tiny erwarten. ResNet18 erreicht dort `0,859 ± 0,018`, Swin-Tiny
`0,852 ± 0,011`. Im Test kommt der Vorsprung von ResNet18 vor allem bei Bauhaus
und International zustande. ResNet18 verwechselt diese Klassen 12-mal direkt,
Swin-Tiny 22-mal. Bei Gotik und Romanik liegen die Werte mit 6 und 7 fast
gleichauf.

Bei 175 von 200 Testbildern sagen die neuronalen Modelle dieselbe Klasse voraus.
Unter den übrigen 25 Bildern liegt ResNet18 17-mal allein richtig, Swin-Tiny
8-mal. Der Vorsprung verteilt sich damit auf mehrere Bilder und beruht nicht auf
einem einzelnen Ausreißer.

Beim klassischen Ansatz liegt die größte Schwäche dagegen beim historischen
Klassenpaar. HOG erreicht bei Romanik nur einen Recall von `0,225` und
verwechselt Gotik und Romanik 21-mal direkt. HOG + SVM trennt die beiden Stile
damit deutlich schlechter als die neuronalen Modelle. Die
[finale HOG-Fehlermatrix](reports/figures/final_hog_svm_test_confusion_matrix.png)
zeigt die vollständige Fehlerverteilung.

#### Fehlermatrizen der finalen neuronalen Modelle

<p>
  <img src="reports/figures/final_resnet18_test_confusion_matrix.png"
       alt="Fehlermatrix von ResNet18 auf dem Testdatensatz" width="49%">
  <img src="reports/figures/final_swin_tiny_test_confusion_matrix.png"
       alt="Fehlermatrix von Swin-Tiny auf dem Testdatensatz" width="49%">
</p>

### Explainability-Analyse

Zunächst wurde geprüft, wie ähnlich Grad-CAM und Occlusion beim selben Modell
ausfallen. Für ResNet18 stimmen die Heatmaps im Mittel stärker überein als für
Swin-Tiny. Die mittlere Spearman-Korrelation beträgt `0,386` gegenüber `0,135`.
Auch die jeweils 20 % stärksten Bereiche überlappen sich bei ResNet18 stärker
(`IoU = 0,274` gegenüber `0,160`).

Anschließend wurden die Grad-CAM-Heatmaps der Modelle direkt verglichen. Sie
unterscheiden sich stark: Über alle 200 Testbilder beträgt ihre mittlere
Korrelation `−0,095`. Die 20 % stärksten Bereiche überlappen sich mit einer
mittleren IoU von `0,095`.

![Vergleich von Grad-CAM und Occlusion über alle Testbilder](reports/figures/final_explainability_overview.png)

Ein weiterer Unterschied betrifft die Lage der hervorgehobenen Bereiche. Bei
ResNet18 liegen durchschnittlich 52,7 % der gesamten Grad-CAM-Aktivierung im
mittleren 60 % × 60 %-Bildbereich, bei Swin-Tiny 24,0 %. Dieser stärkere Fokus
auf die Bildmitte geht jedoch nicht systematisch mit einer richtigen Vorhersage
einher und liefert daher keine Erklärung für den Leistungsvorsprung.

![Grad-CAM-Masse im Bildzentrum nach Vorhersagefall](reports/figures/final_grad_cam_central_mass_by_outcome.png)

Die Kennzahlen oben verwenden alle 200 Testbilder. Die folgende Grafik zeigt
dagegen nur zwei gezielt ausgewählte Modellunterschiede.

![Zwei Beispiele mit Grad-CAM und Occlusion](reports/figures/final_explainability_examples_slide.png)

Ergänzend wurde Activation Maximization eingesetzt. Diese Analyse beantwortet
die Forschungsfrage nur indirekt, weil sie keine einzelne Vorhersage
untersucht. Sie verwendet die bereits trainierten Modelle, greift nicht auf
Testbilder zu und erzeugt synthetische Bilder für Klassen und ausgewählte
interne Kanäle. Wiederkehrende Motive sind Bögen, Fensterraster, Dächer und
blockartige Fassaden. Die Bilder sind keine natürlichen Klassenprototypen.

![Klassenbezogene Activation Maximization im Modellvergleich](reports/figures/class_activation_maximization_comparison.png)

Die Explainability-Analyse zeigt räumliche Unterschiede zwischen den Modellen.
Sie belegt weder, dass ResNet18 allgemein besser erklärbar ist, noch dass die
markierten Bereiche den Leistungsunterschied verursachen. Außerdem gibt es
keine Ground Truth, mit der sich eine „richtige“ Heatmap überprüfen ließe.

### Grenzen

- Das Projekt verwendet nur 5 der 25 verfügbaren Klassen. Die Ergebnisse gelten
  deshalb nur für diese Auswahl.
- Alle Testbilder stammen aus demselben Ausgangsdatensatz. Die Übertragbarkeit
  auf andere Bildquellen bleibt offen.
- Die manuelle Prüfung deckt das Training nur teilweise ab.
- Die Explainability-Verfahren zeigen keine gesicherte Ursache für eine
  Modellentscheidung.

Die [finalen Tabellen](reports/tables/) enthalten die vollständigen Kennzahlen.
