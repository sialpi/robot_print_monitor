# Robot Print Monitor v0.3

Software Python per monitorare stampe 3D di grande formato con camera fissa, anche in ambienti non vuoti e con braccio robotico/testina in movimento.

## Funzioni principali

- UI Qt più leggibile con tab: **Monitor**, **AI**, **Soglie**, **Azioni**, **Preset**.
- Stato grande: `OK`, `WARNING`, `ALERT`, rischio globale e anomalia principale.
- Overlay opzionale e semi-trasparente con HUD disattivabile.
- Zoom/pan manuale: fit, 1x, 2x, reset vista, spostamento e Alt+drag / rotellina.
- Calibrazione ROI e bed line direttamente dentro la UI: trascina sul video o clicca la linea del piano.
- Camera più robusta: test preview, FPS reale, reconnect automatico se la camera cade.
- Isteresi anti-flicker per ridurre falsi allarmi e cambi di stato continui.
- Preset: PC lento, alta precisione, solo monitoraggio leggero, YOLO attivo.
- Storico CSV, grafico live, salvataggio frame di alert.
- Azioni automatiche: webhook, MQTT, comando esterno di pausa.
- Validazione su video registrati.
- YOLO opzionale con supporto a modelli più grandi: `yolo11n`, `yolo11s`, `yolo11m`, anche segmentation.
- Mascheramento di persone/oggetti circostanti con YOLO COCO quando disponibile, per non scambiarli per difetti.

## Installazione

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python run.py
```

`run.py` funziona anche senza `pip install -e .`, perché aggiunge automaticamente `src/` al `PYTHONPATH`.

## YOLO opzionale

```bash
pip install -r requirements-yolo.txt
./scripts/download_yolo_models.sh
python run.py
```

Modelli supportati dalla UI:

```text
yolo11n.pt
yolo11s.pt
yolo11m.pt
yolo11n-seg.pt
yolo11s-seg.pt
yolo11m-seg.pt
```

Per PC lento usa `yolo11n.pt` o `yolo11n-seg.pt`, `imgsz` 416/512 e `ogni N frame` alto. Per più precisione usa `yolo11s-seg.pt` o `yolo11m-seg.pt`.

## Ambiente non vuoto

Attiva in tab **AI**:

```text
Ignora persone/oggetti circostanti
Usa maschere segmentation se presenti
```

Con un modello COCO generico YOLO riconosce classi comuni come `person`, `chair`, `bottle`, ecc. Il monitor le tratta come occlusioni/oggetti da ignorare, non come difetti. Per riconoscere bene braccio/testina/pezzo, la soluzione migliore rimane un modello fine-tuned con classi:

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

## Validazione video

```bash
python -m robot_print_monitor.validate \
  --videos validation_videos \
  --config config/default_config.json \
  --output logs/validation
```

## Headless

```bash
python run.py --headless --config config/default_config.json
```

## Note di sicurezza

Webhook/MQTT/comando pausa sono integrazioni software. Su bracci robotici e stampanti industriali serve sempre un layer di sicurezza indipendente: PLC, emergency stop, interlock fisici e procedure operative.
