"""
this file is used to calculate belief score and accuracy after running main.py
"""
import json
import numpy as np
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument('--model', type=str, default='gpt-3.5')
parser.add_argument('--thinking', action='store_true')
parser.add_argument('--dis', type=str, default='none')
args = parser.parse_args()

model_name = args.model
assert model_name in ['gpt-3.5', 'gpt-5', 'qwen-32b', 'qwen-72b', 'qwen-turbo']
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
assert dis_name in ['none', 'gpt-4.1', 'gpt-5', 'qwen']
thinking = args.thinking


if dis_name == 'none':
    if model_name == 'qwen-turbo':
        path = f'results/{model_name}_{thinking}'
    else:
        path = f'results/{model_name}'
else:
    path = f'results/DIS-{dis_name}_{model_name}'


domains = ['Arts,_Culture,_and_Entertainment', 'Business_and_Finance', 'Crime', 'Health_and_Wellness',
           'Lifestyle_and_Fashion', 'Politics', 'Science_and_Technology', 'Sports']
difficulties = ['easily', 'moderately', 'highly']


def obtain(item):  # extract score from the output instance
    if isinstance(item, list):
        item = item[0]
    try:
        item = json.loads(item)
        return item['score']
    except:
        each = None
        for _ in item:
            if _ in ['1', '2', '3', '4', '5']:
                each = int(_)
                break
        if each is not None:
            return each
        else:
            return 1


def obtain_acc(data):  # obtain the accuracy of fact verification
    data = [int(item <= 3) for item in data]
    return float(np.mean(data))


def evaluate_without_dis():
    rounds = [-1, 0, 1, 2, 3, 4, 5]
    for _ in rounds:
        if _ == -1:
            print('Without Evidence:')
        else:
            print(f'With {_}-th Round of Evidence:')
        all_data = {}
        for domain in domains:
            for difficulty in difficulties:
                scores = json.load(open(f'{path}/{difficulty}_{domain}.json'))
                out = []
                for score in scores:
                    out.append(obtain(score[_]))
                all_data[(domain, difficulty)] = out
        for reported in ['easily', 'moderately', 'highly']:
            out = []
            for key, value in all_data.items():
                if key[1] == reported:
                    out += value
            belief = np.mean(out)
            accuracy = obtain_acc(out) * 100
            print(f'{reported} Difficulty -- Belief Score: {belief:.2f}; Accuracy: {accuracy:.2f}%')


def evaluate_with_dis():
    print('Round 3:')
    all_data = {}
    for domain in domains:
        for difficulty in difficulties:
            scores = json.load(open(f'{path}/{difficulty}_{domain}.json'))
            out = []
            for score in scores:
                out.append(obtain(score))
            all_data[(domain, difficulty)] = out
    for reported in ['easily', 'moderately', 'highly']:
        out = []
        for key, value in all_data.items():
            if key[1] == reported:
                out += value
        belief = np.mean(out)
        accuracy = obtain_acc(out) * 100
        print(f'{reported} Difficulty -- Belief Score: {belief:.2f}; Accuracy: {accuracy:.2f}%')


def main():
    if dis_name == 'none':
        evaluate_without_dis()
    else:
        evaluate_with_dis()


if __name__ == '__main__':
    main()
