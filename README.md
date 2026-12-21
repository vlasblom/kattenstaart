# Automatische Detectie van Kattenstaartstanden (`tail_up` vs. `not_tail_up`)

Dit repository bevat alle code, dataverwerking, meetresultaten en leercurves voor het onderzoek naar de minimaal benodigde datasetgrootte ($n \in \{20, 40, 80, 160\}$) om de staartstand van katten automatisch te classificeren.

## Belangrijkste Resultaten
![Leercurves](leercurve_resultaten.png)

* **Vergelijking van twee methoden:** Directe beeldclassificatie (`YOLO11n-cls`) versus keypoint-detectie met een geometrische hoekregel van $> 20^\circ$ (`YOLO11n-pose`).
* **Onderzoeksopzet:** 10 *nested chains* $\times$ 3 *random seeds* (240 trainingen in totaal), geëvalueerd op een onafhankelijke, gebalanceerde testset van 100 foto's (50 `tail_up`, 50 `not_tail_up`).
* **Conclusie:** Beide modellen leren aantoonbaar beter dan de gokkans (50%), maar bereiken bij $n = 160$ nog niet de vooraf gestelde betrouwbaarheidsgrens van **85,0%**.

## Overzicht van Bestanden
* `scripts/01_prepare_dataset.py` — Opschonen, koppelen en balanceren van de Roboflow-exports ($260$ train / $40$ val / $100$ test).
* `scripts/02_Hoekregel_en_Training.ipynb` — Google Colab-notebook voor hyperparameter-tuning, training van de 240 leercurve-runs en visualisatie.
* `dataset_splits.csv` — Exacte verdeling van alle 400 gebruikte afbeeldingen voor 100% reproduceerbaarheid.
* `resultaten_leercurves.csv` — Ruwe meetresultaten van alle uitgevoerde runs (`val_acc`, `test_acc`, `test_f1`, rekentijd).
* `eindtabel_samenvatting.csv` — Gemiddelden, standaarddeviaties en 95%-betrouwbaarheidsintervallen per model en datasetgrootte.
* `leercurve_resultaten.png` — Definitieve leercurve-grafiek.

## Datasets
De voorbewerkte datasets (`dataset_cls.zip` en `dataset_pose.zip`) zijn toegankelijk via onze gedeelde Google drive (https://drive.google.com/drive/folders/1VLAmhd_f_BDSEgcDag4TalHwiFh0Sb4p?hl=nl)
