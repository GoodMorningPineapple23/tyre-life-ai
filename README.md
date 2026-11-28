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



## Some Important Observations
In my notes at end of .ipynb file, You can see in the table in some readings, both good/bad have accuracy of 5/6. First of all, I determined this visually by looking at the 6 randomly generate photos. And in all of these scenarios, the problem was that the photo was zoomed in so much that it was impossible to determine the quality of the car. ONe could only see the black surface, without knowing the tread or wear. So try to minimise using these images(close-ups) to improve accuracy. This concept is called human baseline.
Solution: Remove them with a clear rule applied to the whole dataset (for example, "no visible tread pattern or sidewall"), not just from the test set. Removing only the hard examples from the test set makes accuracy look better than it really is.