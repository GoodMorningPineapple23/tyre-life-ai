# Tyre Life AI

Take a photo of a tyre and get an estimate of its condition and how much life it has left.

> 🚧 Work in progress. A live demo, results and a demo GIF will go here.

## Plan
- **V1:** classify tyre condition (`good` / `worn` / `bald` / `cracked`) and turn it into a rough life estimate.
- **V2:** predict tread depth in millimetres from photos measured with a tread depth gauge.

## Architecture
```
[Next.js frontend]  --upload photo-->  [FastAPI backend]  --runs-->  [model (.onnx)]
     (Vercel)                         (Hugging Face Spaces)
        <------ JSON: condition, confidence, estimated life, warnings ------
```

## Run locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then paste your Roboflow API key into .env
```

## Datasets
_Sources and licenses will be listed here._

## Disclaimer
This is an estimate, not a replacement for a tread depth gauge or a mechanic's inspection.
