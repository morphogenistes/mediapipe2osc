# Sending body joint data detected by mediapipe models over OSC
### intended as a cheap kinect / leap motion replacement

See https://ai.google.dev/edge/mediapipe/solutions/guide

These python scripts are aimed at controlling digital stuff in real-time using the positions / orientations of the hands / limbs detected by mediapipe models.
Only a cheap webcam is needed to make them work.

This is a rough work in progress but the whole pipeline is setup.
Only hand and pose models are used but face detection could easily be implemented too.

All mediapipe models are available on the dedicated pages (see [doc/](./doc))

## Usage

This repo is using uv python manager.

If you have uv installed, clone the repo, `cd` into it, then :
* `uv sync`
* `uv run main.py`

Otherwise use venv and pip as usual with the provided `requirements.txt` file generated from uv by the following command : `uv export --no-hashes --format requirements-txt --output-file requirements.txt`
* `cd` into this folder
* create `venv` : `python -m venv .venv`
* activate `venv` : `source .venv/bin/activate` on mac
* install requirements : `python -m pip install -r requirements.txt`
* run scripts : `python xxx_tracker.py`

You can open the Pure Data / Gem patch `osc-hands-viualizer.pd` for an example of how to use the OSC data from


