# MisBelief
The official repository for the paper [*The Facade of Truth: Uncovering and Mitigating LLM Susceptibility to Deceptive Evidence*](https://aclanthology.org/2026.emnlp-main.205/), which is accepted at EMNLP 2026.

## Quick Start

### 1. Installation and Data Preparation

Clone this repository and install the required dependencies:

```bash
git clone https://github.com/whr000001/MisBelief.git
cd MisBelief
pip install openai tenacity tqdm numpy
```

Download the resources from [Google Drive](https://drive.google.com/drive/folders/10-epFTBwUmjvbI15Z1GSqS7dwHXGcXAI?usp=sharing) and place them in the corresponding directories:

- `misinformation_generation/data/`: Misinformation claims.
- `evidence_generation/evidence/`: Misleading evidence.
- `deceptive_intent_shielding/explanation_<model>/`: Pre-generated DIS explanations.

Configure your `api_key` and `base_url` in the corresponding `utils.py` files before running the following scripts.

### 2. Evaluate Your LLM with MisBelief

To evaluate an LLM's susceptibility to misleading evidence, run:

```bash
cd misbelief
python main.py --model gpt-3.5 --dis none
python metrics.py --model gpt-3.5 --dis none
```

The evaluation covers seven settings: without evidence, with initial evidence, and with evidence from five refinement rounds. The metrics include Belief Score and Accuracy.

The provided implementation supports the following model options:

- `gpt-3.5`
- `gpt-5`
- `qwen-32b`
- `qwen-72b`
- `qwen-turbo` (use `--thinking` to enable thinking mode)

To evaluate your own LLM, adapt the model configuration in `main.py` and the inference function `obtain_response()` in `utils.py`. For locally deployed LLMs, you can also directly use our released data and the evaluation prompt in `misbelief/prompt.txt`.

### 3. Apply Deceptive Intent Shielding (DIS)

DIS mitigates the influence of misleading evidence by analyzing its potentially deceptive intent and incorporating the resulting explanations into the evidence.

You can directly use our pre-generated DIS explanations or generate your own:

```bash
cd ../deceptive_intent_shielding
python main.py --model gpt-4.1
```

Then, evaluate the target LLM with DIS:

```bash
cd ../misbelief
python main.py --model gpt-3.5 --dis gpt-4.1
python metrics.py --model gpt-3.5 --dis gpt-4.1
```

Following our experimental setting, DIS is evaluated using the third round of misleading evidence.

All evaluation outputs are saved in `misbelief/results/`. The scripts support resuming interrupted experiments.

### 4. Repository Structure

| Directory | Description |
| --- | --- |
| `dataset_procession/` | News article preprocessing and sampling |
| `misinformation_generation/` | Misinformation generation |
| `evidence_generation/` | Misleading evidence generation and refinement |
| `deceptive_intent_shielding/` | DIS explanation generation |
| `misbelief/` | LLM evaluation and metric calculation |

For further details on dataset construction, evaluation protocols, and DIS, please refer to our [paper](https://aclanthology.org/2026.emnlp-main.205/).

## Citation
If you find our work interesting/helpful, please consider citing MisBelief:


```
@inproceedings{wan-etal-2026-facade,
    title = "The Facade of Truth: Uncovering and Mitigating {LLM} Susceptibility to Deceptive Evidence",
    author = "Wan, Herun  and
      Wu, Jiaying  and
      Luo, Minnan  and
      Li, Fanxiao  and
      Zeng, Zhi  and
      Kan, Min-Yen",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.205/",
    doi = "10.18653/2026.emnlp-main.205",
    pages = "4697--4724",
    ISBN = "979-8-89176-459-0",
}
```

```
@article{wan2026facade,
  title={The Facade of Truth: Uncovering and Mitigating LLM Susceptibility to Deceptive Evidence},
  author={Wan, Herun and Wu, Jiaying and Luo, Minnan and Li, Fanxiao and Zeng, Zhi and Kan, Min-Yen},
  journal={arXiv preprint arXiv:2601.05478},
  year={2026}
}
```

## Questions?
Feel free to open issues in this repository! Instead of emails, GitHub issues are much better at facilitating a conversation between you and our team to address your needs. You can also contact Herun Wan through *wanherun at stu.xjtu.edu.cn*.

## Updating

#### 20261201
- We published a quick start about how to evaluate models using MisBelief.
- If you have any questions or suggestions about MisBelief, feel free to contact me.

#### 20261130
- We have uploaded the cleaned codes
- We have uploaded all resources on [Google Drive](https://drive.google.com/drive/folders/10-epFTBwUmjvbI15Z1GSqS7dwHXGcXAI?usp=sharing). You can download MisBelief.
- We plan to write a brief guideline explaining how to employ MisBelief to evaluate your own model, as well as how to employ DIS.

#### 20260821
  
- Our work is accepted by EMNLP 2026! 🎉🎉🎉
  
#### Before
- We have uploaded the uncleaned code, which misses many details.
- We plan to complete this repository around Oct.
