# Object Detection Project — MobileNetV2 & YOLOv8

## Introduction

Ce projet consiste en la réalisation d’un système intelligent de reconnaissance et de détection d’objets en temps réel basé sur l’intelligence artificielle et le Deep Learning.

L’objectif principal est de comparer deux approches différentes :

Une approche basée sur les réseaux de neurones convolutifs (CNN) utilisant MobileNetV2.
Une approche moderne de détection d’objets utilisant YOLOv8.

Le projet a été développé à l’aide de Python, TensorFlow, OpenCV, Streamlit et Ultralytics YOLO.

Ce travail a été réalisé dans le cadre du module Traitement d’Image sous l’encadrement de M. Lachkar Abdelmounaïm, à l’École Nationale des Sciences Appliquées de Tanger (ENSA Tanger).

---

# Technologies utilisées

* Python 3.11
* TensorFlow / Keras
* OpenCV
* Streamlit
* NumPy
* MobileNetV2
* YOLOv8
* Ultralytics
* Git & GitHub

---

# Structure du projet

```bash
object-detection/

├── dataset/                 # Dataset des classes
│
├── app.py                   # Interface Streamlit - Version MobileNetV2
├── train.py                 # Entraînement du modèle
├── predict.py               # Prédiction locale
├── augment.py               # Data augmentation
├── model.h5                 # Modèle entraîné
│
├── yolo/
│   ├── yolo_app.py          # Détection YOLOv8
│   └── yolov8n.pt           # Modèle YOLOv8 pré-entraîné
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Partie 1 — Approche MobileNetV2

## Description

Cette partie du projet implémente un système de reconnaissance d’objets basé sur le Deep Learning sans utiliser YOLO.

Le système utilise :

* une dataset personnalisée,
* du Data Augmentation,
* MobileNetV2 via Transfer Learning,
* TensorFlow/Keras.

---

# Prétraitement des données

Les images sont :

* redimensionnées en 224×224,
* normalisées avec `preprocess_input`,
* augmentées automatiquement afin d’améliorer la généralisation du modèle.

---

# Data Augmentation

Les transformations appliquées incluent :

* rotation,
* zoom,
* variation de luminosité,
* translation,
* retournement horizontal.

Objectif :
augmenter artificiellement la diversité du dataset et limiter l’overfitting.

---

# Entraînement du modèle

Le modèle est entraîné avec :

* TensorFlow,
* MobileNetV2,
* EarlyStopping,
* ModelCheckpoint,
* validation split.

Résultat obtenu :

* Validation Accuracy ≈ 92%

---

# Lancement de l’application Streamlit

## Installation

```bash
pip install -r requirements.txt
```

## Exécution

```bash
streamlit run app.py
```

---

# Fonctionnalités

* Upload d’image
* Webcam temps réel
* Affichage du niveau de confiance
* Top Predictions
* Gestion des objets inconnus

---

# Partie 2 — Approche YOLOv8

## Description

Cette partie utilise YOLOv8 afin de comparer une approche industrielle moderne avec l’approche manuelle réalisée précédemment.

YOLO permet :

* la détection multi-objets,
* les bounding boxes,
* la détection temps réel,
* une meilleure robustesse.

---

# Lancement de YOLO

## Installation

```bash
pip install ultralytics
```

## Exécution

```bash
python yolo/yolo_app.py
```

---

# Fonctionnalités YOLO

* Détection temps réel
* Multi-objets
* Bounding boxes
* Confidence score
* Webcam live

---

# Comparaison des deux approches

| Critère                   | MobileNetV2 | YOLOv8     |
| ------------------------- | ----------- | ---------- |
| Détection multi-objets    | ❌           | ✅          |
| Bounding boxes            | ❌           | ✅          |
| Complexité pédagogique    | ✅ élevée    | moyenne    |
| Rapidité                  | moyenne     | élevée     |
| Facilité d’implémentation | moyenne     | élevée     |
| Approche industrielle     | limitée     | excellente |

---

# Résultats

Le système MobileNetV2 a obtenu une précision de validation supérieure à 92%.

YOLOv8 offre :

* une meilleure robustesse,
* une détection multi-objets,
* une vitesse plus élevée.

---

# Objectif pédagogique

Ce projet permet de :

* comprendre le fonctionnement des CNN,
* apprendre le Transfer Learning,
* manipuler TensorFlow et OpenCV,
* comparer une approche manuelle avec YOLO,
* comprendre les limites des modèles classiques.

---

# Auteur

Projet réalisé par :

Salma Marzouk 

Douae Rajei

---

# Remarques

* Les fichiers lourds (`.h5`, `.pt`, `venv`) sont ignorés via `.gitignore`
* Le projet peut fonctionner sur CPU sans GPU
* YOLOv8n a été choisi pour sa légèreté et sa rapidité
