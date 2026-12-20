# ModSense model card

This card is local. It has not been uploaded to Hugging Face.

## What runs where

| Role | Runtime | Identifier | Hugging Face page |
| --- | --- | --- | --- |
| Primary-school lesson text and illustration keyword | Ollama on `127.0.0.1:11434` | `gemma3:4b` | [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it) |
| Fire and smoke detector weights | Ultralytics YOLO, not shipped in this sample | Download source used by the private tree | [rabahdev/fire-smoke-yolov8n](https://huggingface.co/rabahdev/fire-smoke-yolov8n) |

The Ollama tag is a local quantized build. The Hugging Face page is the upstream Gemma 3 4B instruction model card. This repository does not vendor those weights, and it does not fine-tune Gemma.

Pose, tracking, fall rules, and the other detector slots do not call Hugging Face at inference time. The public sample does not load `.pt` files. A local pose demo can load a checkpoint you supply.

## Why the card exists

A reviewer can see which public model page corresponds to the lesson model, under which license that upstream model is released, and which ModSense decision the language model is allowed to make.

The language model writes one short lesson sentence and a local illustration keyword. Fight, knife, weapon, and fall decisions stay on the detector slots and the kinematic rule.

## License and access

`google/gemma-3-4b-it` is gated on Hugging Face. Access requires a Hugging Face login and acceptance of the [Gemma Terms of Use](https://gemma.ai/resources/terms/). Redistributing Gemma weights is a separate act from running an Ollama tag that is already installed on the machine.

ModSense does not need a Hugging Face account to run the sample in this repository.

## How to check the local lesson model

```bash
python cognitive_demo.py --probe
python cognitive_demo.py --tool quiz --prompt "plants need light"
```

`--probe` reports whether Ollama is reachable and whether `gemma3:4b` is installed. A successful lesson reply sets `source` to `ollama`. If the daemon is down, the same command returns the on-disk lesson pair with `source` set to `local`.

## Limits

No lesson-quality score, fall accuracy, or detector mAP is stated on this card. Those measurements are not in this repository.
