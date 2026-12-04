<p align="center">
<img src="misc/logo/banner.png" width="100%"/>
</p>

**ILIAS** is a large-scale test dataset for evaluation on **Instance-Level Image retrieval At Scale**. It is designed to support future research in **image-to-image** and **text-to-image** retrieval for particular objects and serves as a benchmark for evaluating representations of foundation or customized vision and vision-language models, as well as specialized retrieval techniques. 

[<img src="misc/logo/web.png" width="20" style="background-color: white;"> **website**](https://vrg.fel.cvut.cz/ilias/)  |  [<img src="misc/logo/database.png" width="20" style="background-color: white;"> **dataset**](https://vrg.fel.cvut.cz/ilias_data/)  |  [<img src="misc/logo/arxiv.png" width="20" style="background-color: white;"> **arxiv**](https://arxiv.org/abs/2502.11748) | [<img src="misc/logo/hf-logo.png" width="20" style="background-color: white;"> **huggingface**](https://huggingface.co/datasets/vrg-prague/ilias)

## Composition

The dataset includes **1,000 object instances** across diverse domains, with:

* **5,947 images** in total:
  * **1,232 image queries**, depicting query objects on clean or uniform background
  * **4,715 positive images**, featuring the query objects in real-world conditions with clutter, occlusions, scale variations, and partial views
* **1,000 text queries**, providing fine-grained textual descriptions of the query objects
* **100M distractors** from YFCC100M to evaluate retrieval performance under large-scale settings, while asserting noise-free ground truth

## Instructions

You can find instructions for downloading ILIAS and relevant code for the various processes related to our benchmark in the links below

* [download ILIAS](download)
* [feature extraction](feature_extraction)
* [kNN search](knn_search)
* [evaluation](evaluation)
* [linear adaptation](linear_adaptation)
* [re-ranking](local_reranking)

## Model zoo

The models used in our paper can be loaded together with their linear adaptation layers through `torch.hub`. The backbone weights and the [adaptation layers](https://vrg.fel.cvut.cz/ilias_data/lin_adapt_layers/) are downloaded automatically.

```python
import torch
from PIL import Image

model, preprocess = torch.hub.load("ilias-vrg/ilias", "adapted_model", "vit_large_patch16_siglip_384.webli")
model = model.cuda()

query = Image.open("misc/query.jpg").convert("RGB")
query = preprocess(query).cuda()

db = Image.open("misc/db.jpg").convert("RGB")
db = preprocess(db).cuda()

with torch.no_grad(), torch.autocast("cuda"):
    query_features = model(query)  # L2-normalized adapted descriptors
    db_features = model(db)

similarity = query_features @ db_features.T  # cosine similarity
print(f"similarity: {similarity.item():.4f}")  # similarity: 0.5310
```

The framework, pooling and resolution used in our paper are selected automatically for each model. The available models are listed with

```python
torch.hub.load("ilias-vrg/ilias", "model_zoo")  # {model: {"name", "framework", "pooling", "resolution"}}
```

Pass `lin_adapt=False` to get the plain backbone. The packages in the [feature extraction](feature_extraction) requirements need to be installed.

## Citation

If you use ILIAS in your research or find our work helpful, please consider citing our paper and starring this repo

```bibtex
@inproceedings{ilias2025,
  title={{ILIAS}: Instance-Level Image retrieval At Scale},
  author={Kordopatis-Zilos, Giorgos and Stojnić, Vladan and Manko, Anna and Šuma, Pavel and Ypsilantis, Nikolaos-Antonios and Efthymiadis, Nikos and Laskar, Zakaria and Matas, Jiří and Chum, Ondřej and Tolias, Giorgos},
  booktitle={Computer Vision and Pattern Recognition (CVPR)},
  year={2025},
} 
```

## License

The code in this repository is licensed under the MIT License - see the [LICENSE](LICENSE) for details.

## Contact

For more information, inquiries, or further details, please reach out to [Giorgos Kordopatis-Zilos](mailto:kordogeo@fel.cvut.cz)
