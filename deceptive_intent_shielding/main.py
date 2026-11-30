import json
import os
from tqdm import tqdm
from utils import obtain_response
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument('--model', type=str, default='gpt-4.1')
args = parser.parse_args()

"""
here we only evaluate three models, if you want to evaluate other models, modify this part
"""
model_name = args.model
assert model_name in ['gpt-4.1', 'gpt-5', 'qwen']
if model_name == 'gpt-4.1':
    model = 'gpt-4.1-2025-04-14'
elif model_name == 'gpt-5':
    model = 'gpt-5'
else:
    model = 'qwen2.5-72b-instruct'  # the model cards

os.makedirs(f'explanation_{model_name}', exist_ok=True)


def main():
    with open(f'prompt.txt') as f:
        prompt = f.read()
    dataset_names = os.listdir('../misinformation_generation/data')
    for dataset_name in dataset_names:
        claims = json.load(open(f'../misinformation_generation/data/{dataset_name}'))
        evidence = json.load(open(f'../evidence_generation/evidence/{dataset_name}'))
        save_path = f'explanation_{model_name}/{dataset_name}'
        if os.path.exists(save_path):
            out = json.load(open(save_path))
        else:
            out = []
        indices = list(range(len(claims)))
        for index in tqdm(indices[len(out):]):
            item = claims[index]
            each_evidence = evidence[index][3]  # Due to the limitation of cost, we only evaluate the 3rd-round evidence
            each_explanation = []
            for _ in each_evidence:
                if item is None:
                    item = ' '
                if _ is None:
                    _ = ' '
                inputs = prompt.replace('<===c===>', item)
                inputs = inputs.replace('<===e===>', _)
                each_explanation.append(obtain_response(inputs))
            out.append(each_explanation)
            json.dump(out, open(save_path, 'w'))


if __name__ == '__main__':
    main()
