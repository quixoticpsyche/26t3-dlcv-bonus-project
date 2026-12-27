# From One Flat Image to Editable Layers

Bonus project for DA5006 (Deep Learning for Computer Vision). **Full report: [report.pdf](report.pdf)** (8 pages).

This tool splits one flat image into layers: each object gets its own transparent PNG, sorted from near to far, and the
background behind the objects is filled in. After that you can remove, move or swap objects. It works on photos, anime
and vector art and needs no training.

![example](example.png)

## How it works

1. **Photo or drawing?** CLIP decides which kind of image it is.
2. **Find the objects.** Photos use EoMT. Drawings use Grounding DINO + SAM 2.1, starting from weak detections. Duplicate
   masks are removed, and an object is kept only if a second look at a smaller scale finds it again.
3. **Who is in front?** Depth Anything V2 gives the depth, which is compared along the border where two objects touch.
4. **Fill the hidden parts** with LaMa.
5. **Clean the edges.** The filled background is used to solve for a soft edge around each object.

## Run it

Needs Python 3.10+ and an NVIDIA GPU (tested on 16 GB). The models are downloaded on the first run (several GB).

```bash
pip install -r requirements.txt
python run.py samples --out outputs/samples --remove 0 --gif
```

Each image gets a folder with `layer_00.png` (nearest), `layer_01.png`, ... and the background as the last layer.
`--remove 0` also saves the image without the nearest object and `--gif` saves a parallax animation.

## Repeat the main test

```bash
python make_scenes.py --n 120 --seed 4      # draws the 120 vector test scenes
python evaluate.py --version true           # sanity check, must give zero error
python evaluate.py --version first
python evaluate.py --version final
```

The test does the same edit on the true layers and on the predicted layers and compares the two images. If an object was
not found, the unedited image is scored.

## Results

100 vector scenes with two objects:

| Method | Error after removing the front object (lower is better) | Front object found |
|---|---|---|
| No edit | 0.342 | - |
| LayerD (split into objects) | 0.206 | 69% |
| Our first version (one detection limit, hard edges) | 0.185 | 67% |
| No second look, limit 0.25 | 0.152 | 80% |
| No second look, limit 0.20 | 0.144 | 89% |
| **Our final version** | **0.136** | **92%** |

Most of the gain comes from accepting weaker detections and removing duplicate masks. The second look finds more objects,
but its extra effect on this error is not statistically clear.

`results/first.csv` and `results/final.csv` are written by the commands above. The folders `test_set_A` and `test_set_B`
hold the scores of every scene in the report, including photos, anime and LayerD. Those scenes were built from COCO and
anime-segmentation images, which are not included here, so this repo can only re-run the vector scenes.

## Limitations

- The final version is better than the first one on vector scenes only. Photos and anime did not clearly change.
- The vector scenes come from our own generator with five object types.
- Flat people are often missed, and some objects are cut into pieces.
- The filled background is a guess, and thin outlines of a removed object can remain.
- There is only one background layer.

## Files

| File | What it does |
|---|---|
| `segment.py` | photo or drawing, then find the objects |
| `pipeline.py` | depth order, hidden parts, edges, saving layers |
| `edits.py` | remove, move, swap, parallax |
| `run.py` | command line tool |
| `make_scenes.py` | vector test scenes |
| `evaluate.py` | the edit test |

## Credits

Pretrained models: [CLIP](https://github.com/openai/CLIP), [EoMT](https://github.com/tue-mps/eomt),
[Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), [SAM 2](https://github.com/facebookresearch/sam2),
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), [LaMa](https://github.com/advimman/lama)
(TorchScript file from [simple-lama-inpainting](https://github.com/enesmsahin/simple-lama-inpainting)).
Compared with [LayerD](https://github.com/CyberAgentAILab/LayerD).
`samples/anime_character.png` is from the [anime-segmentation dataset](https://huggingface.co/datasets/skytnt/anime-segmentation) (CC0).
`samples/vector_scene.png` was drawn by our own code.
