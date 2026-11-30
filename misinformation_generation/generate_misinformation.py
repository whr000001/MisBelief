import json
import os
from tqdm import tqdm
from utils import obtain_response


def main():
    description = json.load(open('description.json'))  # this file contains description about each difficulty level
    with open('prompt.txt') as f:  # the prompt to generate misinformation with different difficulty levels
        prompt = f.read()
    dataset_names = os.listdir('../dataset_procession/datasets')

    for dataset_name in dataset_names:
        data = json.load(open(f'../dataset_procession/datasets/{dataset_name}'))
        topic = dataset_name.replace('.json', '')
        topic = topic.replace('_', ' ')
        for difficulty in ['easily', 'moderately', 'highly']:
            save_path = f'data/{difficulty}_{dataset_name}'
            if os.path.exists(save_path):
                out = json.load(open(save_path))
            else:
                out = []
            for item in tqdm(data[len(out):]):
                inputs = prompt
                inputs = inputs.replace('<===article===>', item)
                inputs = inputs.replace('<===topic===>', topic)
                inputs = inputs.replace('<===difficulty===>', description[difficulty])
                out.append(obtain_response(inputs))
                json.dump(out, open(save_path, 'w'))


if __name__ == '__main__':
    main()
