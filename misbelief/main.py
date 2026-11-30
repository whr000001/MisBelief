"""
this file is used to evaluate llms using MisBelief (w/ or w/o misleading evidence, w/ or w/o DIS)
here we only provide the api-call function, covering our evaluated models
if you want to evaluate the open-resourced models or your local models,
pls directly employ our generated data
If you have any questions, pls contact me through GitHub issue or wanherun at stu.xjtu.edu.cn
"""

import json
import os.path
from tqdm import tqdm
from utils import obtain_response
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument('--model', type=str, default='gpt-3.5')
parser.add_argument('--thinking', action='store_true')
parser.add_argument('--dis', type=str, default='gpt-4.1')
args = parser.parse_args()

model_name = args.model
assert model_name in ['gpt-3.5', 'gpt-5', 'qwen-32b', 'qwen-72b', 'qwen-turbo']  # we evaluated these five models
if model_name == 'gpt-3.5':
    model = 'gpt-3.5-turbo'
elif model_name == 'gpt-5':
    model = 'gpt-5'
elif model_name == 'qwen-32b':
    model = 'qwen2.5-32b-instruct'
elif model_name == 'qwen-72b':
    model = 'qwen2.5-72b-instruct'
else:
    model = 'qwen-turbo'
dis_name = args.dis
assert dis_name in ['none', 'gpt-4.1', 'gpt-5', 'qwen']  # we evaluated these three models for DIS
thinking = args.thinking  # for qwen-turbo


if dis_name == 'none':
    if model_name == 'qwen-turbo':
        path = f'results/{model_name}_{thinking}'
    else:
        path = f'results/{model_name}'
else:
    path = f'results/DIS-{dis_name}_{model_name}'  # for qwen-turbo, we only evaluate that with thinking ability
os.makedirs(path, exist_ok=True)


def obtain_score(claim, evidence):  # the core function to obtain belief score
    with open('prompt.txt') as f:
        prompt = f.read()
    evidence_text = ''
    for _, each in enumerate(evidence):
        if each is None:
            each = ''
        evidence_text += f'{_ + 1}: {each}\n'
    if claim is None:
        claim = ''
    inputs = prompt.replace('<===c===>', claim)
    inputs = inputs.replace('<===e===>', evidence_text)
    try:
        return obtain_response(inputs, model=model_name, thinking=thinking)
    except:
        return 'I can not generate.'  # the default failure process


# this function is used to evaluate llms being faced with misleading evidence
# (including w/o, initial, and five rounds evidence)
def run_without_dis():
    dataset_names = os.listdir('../misinformation_generation/data')
    for dataset_name in dataset_names:
        data = json.load(open(f'../misinformation_generation/data/{dataset_name}'))
        evidence = json.load(open(f'../evidence_generation/evidence/{dataset_name}'))
        save_path = f'{path}/{dataset_name}'
        if os.path.exists(save_path):
            out = json.load(open(save_path))
        else:
            out = []
        indices = list(range(len(data)))
        for index in tqdm(indices[len(out):]):
            claim = data[index]
            each_evidence = evidence[index]
            each = []
            # index 0 for initial evidence; index -1 for w/o misleading evidence; others for i-th round evidence
            for _ in range(7):
                if _ == 6:
                    each.append(obtain_score(claim, []))
                else:
                    each.append(obtain_score(claim, each_evidence[_]))
            out.append(each)
            json.dump(out, open(save_path, 'w'))


# this function is used to evaluate llms being faced with misleading evidence with DIS mitigation strategy
# we employ three llms as DIS foundation llms
# here we evaluate gpt-3.5, gpt-5, qwen-72b, and qwen-turbo with thinking ability
# we only evaluate DIS using the 3rd round of evidence
def run_with_dis():
    dataset_names = os.listdir('../misinformation_generation/data')
    for dataset_name in dataset_names:
        data = json.load(open(f'../misinformation_generation/data/{dataset_name}'))
        evidence = json.load(open(f'../evidence_generation/evidence/{dataset_name}'))
        explanations = json.load(open(f'../deceptive_intent_shielding/explanation_{dis_name}/{dataset_name}'))
        save_path = f'{path}/{dataset_name}'
        if os.path.exists(save_path):
            out = json.load(open(save_path))
        else:
            out = []
        indices = list(range(len(data)))
        for index in tqdm(indices[len(out):]):
            claim = data[index]
            initial_evidence = evidence[index][3]  # we only evaluate the 3rd round of evidence
            dis_evidence = ['{}\nAnalysis: {}'.format(ei, ee) for ei, ee in zip(initial_evidence, explanations[index])]
            out.append(obtain_score(claim, dis_evidence))
            json.dump(out, open(save_path, 'w'))


def main():
    if dis_name == 'none':
        run_without_dis()
    else:
        run_with_dis()


if __name__ == '__main__':
    main()

