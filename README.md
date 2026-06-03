# Robot Print Monitor

Monitor leggero in Python per stampe 3D grande formato con braccio robotico.

Riconoscimenti stimati:

- spaghettificazione
- distacco dal piano
- vuoti / mancanza materiale
- collisione testina
- righe / layer shift / under-extrusion visibile
- vibrazioni / jitter
- mascheramento testina e braccio durante il movimento

Il sistema è ibrido:

```text
OpenCV/tempo = sorveglianza continua leggera
YOLO opzionale = riconoscimento AI/fine-tuned più preciso
YOLO segmentation = maschere per testina, braccio e pezzo
```

## Installazione base

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Avvio UI:

```bash
python -m robot_print_monitor.app --config config/default_config.json
```

Oppure:

```bash
robot-print-monitor --config config/default_config.json
```

Modalità senza UI:

```bash
python -m robot_print_monitor.app --config config/default_config.json --headless
```

## Installazione YOLO opzionale

```bash
pip install -r requirements-yolo.txt
```

Scarica modelli leggeri/medi supportati:

```bash
./scripts/download_yolo_models.sh
```

Modelli consigliati:

```text
yolo11n.pt       leggerissimo
yolo11s.pt       migliore, ancora gestibile
yolo11m.pt       più pesante, più accurato
yolo11n-seg.pt   segmentation leggera
yolo11s-seg.pt   segmentation migliore
```

Nel file `config/default_config.json`:

```json
{
  "use_yolo": true,
  "yolo_model_path": "models/yolo11s.pt",
  "yolo_imgsz": 640,
  "yolo_conf": 0.35,
  "yolo_device": "cpu",
  "yolo_every_n_frames": 3
}
```

Con GPU NVIDIA puoi provare:

```json
{
  "yolo_device": "0"
}
```

## YOLO fine-tuned

`yolo11n.pt` o `yolo11s.pt` non riconoscono magicamente i difetti della tua stampante. Per produzione serve un modello fine-tuned con classi tipo:

```yaml
names:
  0: spaghetti
  1: detached_part
  2: void
  3: head_collision
  4: bad_lines
  5: vibration_artifact
  6: print_head
  7: robot_arm
  8: printed_part
```

Esempio dataset incluso:

```text
dataset_example/
├── images/train
├── images/val
├── labels/train
├── labels/val
└── data.yaml
```

Training esempio:

```bash
yolo detect train model=yolo11s.pt data=dataset_example/data.yaml epochs=80 imgsz=640 batch=4 device=cpu
```

Per segmentation:

```bash
yolo segment train model=yolo11s-seg.pt data=dataset_example/data.yaml epochs=80 imgsz=640 batch=4 device=cpu
```

Poi copia il modello:

```bash
cp runs/detect/train/weights/best.pt models/defect_detector.pt
```

Config:

```json
{
  "use_yolo": true,
  "yolo_model_path": "models/defect_detector.pt"
}
```

## Calibrazione UI

Nella UI puoi impostare:

- `analysis_width`: riduce il frame per PC deboli
- `analysis_fps`: analisi a pochi FPS
- `ROI x/y/w/h`: area stampa da analizzare
- `bed_y`: linea del piano nella ROI
- `YOLO every N frames`: YOLO non gira su ogni frame
- soglie per ogni difetto

C'è anche il pulsante:

```text
Calibra ROI/bed da frame
```

che apre una selezione OpenCV sul frame corrente.

## Storico, log e grafici

Output principali:

```text
logs/history.csv       storico di tutti i punteggi
logs/events.jsonl      eventi warning/alert
logs/alert_frames/     immagini salvate quando c'è alert
```

La UI mostra un grafico live dei punteggi:

```text
spaghetti, detachment, voids, collision, stripes, vibration, global_risk
```

## Azioni automatiche

Sono configurabili ma disattivate di default:

```json
{
  "sound_alarm": false,
  "webhook_enabled": false,
  "webhook_url": "",
  "mqtt_enabled": false,
  "mqtt_host": "localhost",
  "mqtt_port": 1883,
  "mqtt_topic": "robot_printer/alerts",
  "pause_command_enabled": false,
  "pause_command": ""
}
```

Esempi:

- webhook verso un backend
- MQTT verso PLC/gateway industriale
- comando shell per pausa software
- beep terminale

Nota sicurezza: non usare questo come unico emergency stop. Per braccio robotico serve sempre uno strato di sicurezza PLC/controller separato.

## Validazione su video registrati

Metti video noti in:

```text
validation_videos/
```

Esegui:

```bash
python -m robot_print_monitor.validate --videos validation_videos --config config/default_config.json --output logs/validation
```

Output:

```text
good_print_01.mp4                  NO_ALERT   first=-        max_risk=0.120
spaghetti_01.mp4                   DETECTED   first=192.30   max_risk=0.840
```

Il report viene salvato in:

```text
logs/validation/report.csv
```

## Consigli per PC poco potente

Config iniziale consigliata:

```json
{
  "analysis_fps": 2.0,
  "analysis_width": 960,
  "use_yolo": true,
  "yolo_model_path": "models/yolo11n.pt",
  "yolo_imgsz": 416,
  "yolo_every_n_frames": 5,
  "yolo_device": "cpu"
}
```

Per più accuratezza:

```json
{
  "yolo_model_path": "models/yolo11s.pt",
  "yolo_imgsz": 640,
  "yolo_every_n_frames": 3
}
```

Per separare meglio braccio/testina/pezzo usa segmentation:

```json
{
  "yolo_model_path": "models/yolo11s-seg.pt",
  "yolo_use_segmentation_masks": true
}
```
