# OncoView

A local web application for breast cancer progression prediction.

## Run

```bash
cd /root/breast-cancer-app
.venv/bin/python app.py
```

Open http://localhost:5000.

Use **Run demo model** for a synthetic end-to-end dataset, or upload a ZIP containing `train.csv`, `test.csv`, and optional `train/` and `test/` longitudinal CSV folders.

## Deploy on Render

The repository includes `render.yaml`. Create a new Blueprint in Render, connect this repository, and deploy the `oncoview` web service.
